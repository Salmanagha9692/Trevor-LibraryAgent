"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

preprocessor.py — PDF-only hybrid extraction pipeline.

Extraction strategy:
  Layer 1 — pdfplumber native text (layout=False)        → clean linear text
  Layer 2 — pdfplumber table extraction (lines strategy)  → bordered cells: title blocks, schedules, stamp boxes
  Layer 3 — Tesseract OCR (optional, conditional)         → scanned pages only, skipped for fully-scanned docs
  Layer 4 — Signal detection (10 NSW-specific patterns)   → ELISIC-04 §3 permitted signals only
  Layer 5 — Vision rendering (4 representative pages)     → base64 PNG for GPT-4o-mini vision

Signal patterns are production-grade for NSW construction/planning documents.
Sources: EP&A Act 1979 §6.4, Design & Building Practitioners Act 2020,
         AS 1100 title block standard, NSW Planning Portal DA/CC lodgement checklists,
         NSW DA lodgement application guides (Cumberland, Shoalhaven, Mosman councils).

Only .pdf files accepted. All signals are document-intrinsic per ELISIC-04 §3.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import sys
from pathlib import Path

import pdfplumber
from pdf2image import convert_from_path
from PIL import Image

from .models import PageExtractionResult, PreprocessedDocument

# On Windows, try default Tesseract install path if not already on PATH
if sys.platform == "win32":
    _win_tess = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if _win_tess.exists():
        try:
            import pytesseract as _pt
            _pt.pytesseract.tesseract_cmd = str(_win_tess)
        except ImportError:
            pass

logger = logging.getLogger("ask_trevor.librarian.prompt5.preprocessor")


# ─────────────────────────────────────────────────────────────────────────────
# Tesseract availability — checked ONCE at import time, never per-page
# ─────────────────────────────────────────────────────────────────────────────
def _check_tesseract() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        logger.info("Tesseract OCR: available")
        return True
    except Exception:
        logger.warning(
            "Tesseract OCR: NOT available on this system. "
            "Scanned PDFs will be classified using vision images only. "
            "Install: https://github.com/UB-Mannheim/tesseract/wiki"
        )
        return False


TESSERACT_AVAILABLE: bool = _check_tesseract()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
class PreprocessorConfig:
    # pdfplumber table extraction — "lines" strategy finds bordered cells:
    # title blocks, revision schedules, stamp boxes, window/door schedules.
    TABLE_SETTINGS = {
        "vertical_strategy":    "lines",
        "horizontal_strategy":  "lines",
        "snap_tolerance":        3,
        "join_tolerance":        3,
        "edge_min_length":      10,
        "min_words_vertical":    1,
        "min_words_horizontal":  1,
    }

    # Alphanum ratio below which native text is considered unusable (scanned page)
    # Vectorised PDFs typically score 0.85–0.98. Scanned image PDFs score ~0.00.
    OCR_QUALITY_THRESHOLD = 0.50

    # If more than this fraction of pages are image-based → treat whole doc as
    # scanned and skip per-page OCR entirely (use vision images only).
    # Prevents the 300 DPI render-per-page hang on fully scanned documents.
    SCANNED_DOC_THRESHOLD = 0.50

    IMAGE_RENDER_DPI    = 200    # DPI for vision LLM image rendering
    OCR_RENDER_DPI      = 300    # DPI for Tesseract (higher = better accuracy)
    IMAGE_MAX_WIDTH_PX  = 1280   # Max width before resize (controls token cost)

    MAX_VISION_PAGES    = 4      # Pages rendered for LLM vision
    MAX_TEXT_PER_PAGE   = 1500   # Chars of usable text sent to LLM per page
    MAX_TABLE_CHARS     = 500    # Chars per serialised table string
    MAX_TABLES_PER_PAGE = 3      # Tables processed per page

    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL PATTERNS — NSW Production Grade
    #
    # Sources used to derive patterns:
    #   • EP&A Act 1979 (NSW) §6.4 — all statutory certificate definitions
    #   • Design & Building Practitioners Act 2020 — compliance declarations,
    #     registered practitioner obligations, licence number formats
    #   • AS 1100.301 — Technical Drawing: architectural drawing conventions
    #     (mandatory title block fields: drawn by, checked by, scale, revision)
    #   • NSW Planning Portal DA/CC lodgement checklists (multiple councils):
    #     Cumberland, Shoalhaven, Mosman — real document type lists
    #   • Typical NSW DA package: SEE, BASIX cert, shadow diagrams, bushfire
    #     report, geotechnical report, acoustic report, arborist report, etc.
    #   • Post-2020 building framework: DBP Act declarations, compliance certs
    # ─────────────────────────────────────────────────────────────────────────

    # ── 1. Sheet numbering ────────────────────────────────────────────────────
    # Standard "N OF M" format used in coordinated drawing packages.
    # Also captures "SHT 3 OF 11", "PAGE 3 OF 11", and slash format "3/11".
    SHEET_NUMBER_RE = re.compile(
        r'\b(?:SHT\.?\s*|SHEET\s*|PAGE\s*)?(\d{1,3}\s+OF\s+\d{1,3})\b'
        r'|'
        r'\b(?:SHT\.?\s*|SHEET\s*)(\d{1,3})\s*/\s*(\d{1,3})\b',
        re.IGNORECASE,
    )

    # ── 2. Page-type labels — full NSW drawing set vocabulary ─────────────────
    # All sheet types found in NSW DA, CC, and CDC drawing packages.
    # Ordered specific-to-general. Captures multi-word labels correctly.
    PAGE_LABEL_RE = re.compile(
        r'\b('
        # Site / location
        r'SITE\s+ANALYSIS|SITE\s+PLAN|SITE\s+SURVEY|SITE\s+CONTEXT|'
        r'LOCATION\s+PLAN|KEY\s+PLAN|'
        # Floor / layout
        r'GROUND\s+FLOOR\s+PLAN|FIRST\s+FLOOR\s+PLAN|SECOND\s+FLOOR\s+PLAN|'
        r'THIRD\s+FLOOR\s+PLAN|BASEMENT\s+(?:FLOOR\s+)?PLAN|ROOF\s+PLAN|'
        r'MEZZANINE\s+(?:FLOOR\s+)?PLAN|PODIUM\s+(?:FLOOR\s+)?PLAN|'
        r'SET[\s\-]?OUT\s+PLAN|FLOOR\s+PLAN|DEMOLITION\s+PLAN|'
        r'REFLECTED\s+CEILING\s+PLAN|RCP|FITOUT\s+PLAN|'
        # Elevations / sections
        r'(?:NORTH|SOUTH|EAST|WEST|STREET|REAR|SIDE|FRONT)\s+ELEVATION|'
        r'ELEVATION[S]?|SECTION[S]?|CROSS[\s\-]?SECTION|'
        r'LONG(?:ITUDINAL)?\s+SECTION|BUILDING\s+SECTION|'
        r'STREETSCAPE\s+ELEVATION[S]?|'
        # Structural
        r'STRUCTURAL\s+PLAN|FOOTING\s+PLAN|SLAB\s+PLAN|FRAMING\s+PLAN|'
        r'STEEL\s+(?:FRAMING\s+)?LAYOUT|REINFORCEMENT\s+(?:PLAN|DETAIL)|'
        r'PILE\s+(?:LAYOUT|PLAN)|RETAINING\s+WALL\s+(?:PLAN|DETAIL)|'
        # Services / hydraulics (common in CC packages)
        r'HYDRAULIC[S]?\s+PLAN|PLUMBING\s+(?:PLAN|LAYOUT)|DRAINAGE\s+PLAN|'
        r'STORMWATER\s+(?:MANAGEMENT\s+)?PLAN|SEWER\s+(?:PLAN|LAYOUT)|'
        r'ELECTRICAL\s+(?:PLAN|LAYOUT)|MECHANICAL\s+(?:PLAN|LAYOUT)|'
        r'FIRE\s+(?:SERVICES\s+)?PLAN|SPRINKLER\s+PLAN|'
        r'ON[\s\-]SITE\s+DETENTION|OSD\s+PLAN|'
        # Landscape / external works
        r'LANDSCAPE\s+PLAN|LANDSCAPE\s+DESIGN|PLANTING\s+PLAN|'
        r'EXTERNAL\s+WORKS\s+PLAN|PAVING\s+PLAN|EROSION\s+(?:AND\s+SEDIMENT\s+CONTROL\s+)?PLAN|'
        r'SEDIMENT\s+(?:AND\s+EROSION\s+CONTROL\s+)?PLAN|'
        # Detail sheets
        r'CONSTRUCTION\s+DETAIL[S]?|JOINERY\s+DETAIL[S]?|'
        r'WINDOW\s+DETAIL[S]?|DOOR\s+DETAIL[S]?|STAIR\s+DETAIL[S]?|'
        r'BATHROOM\s+DETAIL[S]?|KITCHEN\s+DETAIL[S]?|DETAIL[S]?|'
        # Schedules embedded in drawing sets
        r'WINDOW\s+(?:AND\s+|&\s*)?DOOR\s+SCHEDULE|'
        r'(?:DOOR|WINDOW|ROOM|FINISH(?:ES)?|HARDWARE|FIXTURE|COLOUR|MATERIAL[S]?)\s+SCHEDULE|'
        r'SCHEDULE\s+OF\s+FINISHES|COLOUR\s+SCHEDULE|'
        # Specification / general notes sheets
        r'GENERAL\s+(?:NOTES?|SPECS?|SPECIFICATIONS?)|NOTES?\s+SHEET|'
        r'SPECIFICATION[S]?|PREAMBLE|LEGEND|'
        # NSW compliance / safety sheets (common in CC packages)
        r'WHS|WORK\s+HEALTH\s+(?:AND\s+)?SAFETY|SITE\s+SAFETY\s+PLAN|'
        r'BUSHFIRE\s+(?:ATTACK\s+LEVEL\s+)?(?:NOTES?|PLAN|ASSESSMENT)|'
        r'BAL\s+(?:NOTES?|ASSESSMENT|CONTOUR)|'
        r'ACCESSIBILITY\s+(?:PLAN|NOTES?)|ACCESS\s+(?:PLAN|NOTES?)|'
        r'ENERGY\s+EFFICIENCY\s+(?:NOTES?|PLAN)|'
        r'SHADOW\s+DIAGRAM[S]?|OVERSHADOWING\s+DIAGRAM[S]?|'
        # Cover / index sheets
        r'COVER\s+(?:SHEET|PAGE)|DRAWING\s+(?:INDEX|LIST|REGISTER|SCHEDULE)|'
        r'INDEX\s+(?:SHEET|PAGE)|TITLE\s+(?:SHEET|PAGE)|'
        r'REVISION\s+(?:SCHEDULE|HISTORY|REGISTER)|'
        # Survey / civil (common in DA packages)
        r'SURVEY\s+PLAN|CADASTRAL\s+PLAN|CONTOUR\s+PLAN|'
        r'SUBDIVISION\s+PLAN|LOT\s+LAYOUT|'
        r'ROAD\s+(?:WORKS\s+)?PLAN|CIVIL\s+(?:WORKS\s+)?PLAN|'
        r'NOTIFICATION\s+PLAN|'
        # Perspectives / 3D
        r'PERSPECTIVES?|3D\s+(?:VIEW|RENDER(?:ING)?)|'
        r'VISUALI[SZ]ATION|PHOTOMONTAGE|'
        # Calculation sheets within a drawing set
        r'CALCULATION[S]?\s+SHEET|HYDRAULIC\s+CALCULATION[S]?|'
        r'STRUCTURAL\s+CALCULATION[S]?'
        r')\b',
        re.IGNORECASE,
    )

    # ── 3. Authority stamp / NSW certification language ────────────────────────
    # Covers all EP&A Act §6.4 certificate types with their exact statutory names,
    # certifier licence number formats (BPB legacy, post-2020 DBP Act numbers),
    # BASIX (mandatory NSW energy/water compliance — always accompanies DA/CC),
    # and the standard stamp-box language seen on endorsed drawing sets.
    AUTHORITY_STAMP_RE = re.compile(
        r'('
        # EP&A Act §6.4 statutory certificate names (exact terms)
        r'construction\s+certificate|'
        r'complying\s+development\s+certificate|'
        r'occupation\s+certificate|'
        r'subdivision\s+(?:works\s+)?certificate|'
        r'compliance\s+certificate|'
        r'building\s+information\s+certificate|'
        # Development consent / DA language
        r'development\s+consent|'
        r'development\s+application|'
        r'notice\s+of\s+determination|'
        r'condition[s]?\s+of\s+(?:development\s+)?consent|'
        r'notice\s+of\s+refusal|'
        # Certifier references (pre- and post-2020 frameworks)
        r'principal\s+certif(?:ier|ying\s+authority)|'
        r'registered\s+certifier|'
        r'accredited\s+certifier|'
        r'consent\s+authority|'
        r'private\s+certif(?:ier|ication)|'
        # NSW certifier licence/registration number formats:
        r'\bBPB\s*\d{4,6}\b|'           # legacy Building Professionals Board numbers
        r'\bA[123]\s*\d{5,7}\b|'        # post-2020 DBP Act certifier registration IDs
        # DBP Act 2020 compliance declarations
        r'design\s+compliance\s+declaration|'
        r'building\s+compliance\s+declaration|'
        r'principal\s+(?:design\s+)?compliance\s+declaration|'
        r'regulated\s+design|'
        r'registered\s+(?:design|building)\s+practitioner|'
        # Determination and endorsement language
        r'as\s+determined\s+(?:on|by)|'
        r'determined\s+on\s+\d|'
        r'date\s+of\s+determination|'
        r'these\s+(?:plans|documents)\s+(?:form\s+part\s+of|have\s+been\s+(?:approved|stamped))|'
        r'approved\s+(?:plans\s+and\s+)?(?:specifications?|documents?)|'
        r'stamped\s+(?:approved\s+)?plans|'
        r'endorsed\s+(?:by\s+)?(?:council|certifier|authority)|'
        # Legislation references (strong signal of formal cert/approval doc)
        r'EP&?A\s+Act\s+1979|'
        r'environmental\s+planning\s+and\s+assessment\s+act|'
        r'(?:section|s\.?)\s*(?:6\.[4-9]|6\.1[0-9]|4\.2[5-9]|4\.[34]\d|81A|109C)'
        r'(?:\s+of\s+(?:the\s+)?(?:EP&?A\s+Act|Environmental\s+Planning))?|'
        r'design\s+and\s+building\s+practitioners\s+act|'
        r'DBP\s+Act\s+2020|'
        # BASIX (mandatory NSW energy/water certificate — always accompanies DA or CC)
        r'BASIX\s+certificate|'
        r'BASIX\s+(?:commitment|assessment|number)|'
        r'building\s+sustainability\s+index|'
        # NatHERS thermal rating (accompanies BASIX for new dwellings)
        r'NatHERS|'
        r'nationwide\s+house\s+energy\s+rating\s+scheme|'
        # Certificate reference number patterns seen in stamp boxes
        r'CC\s+No\.?\s*\d|'
        r'DA\s+No\.?\s*\d|'
        r'CDC\s+No\.?\s*\d|'
        r'OC\s+No\.?\s*\d'
        r')',
        re.IGNORECASE,
    )

    # ── 4. Drawing sheet codes (AS 1100 / NSW practice) ───────────────────────
    # NSW discipline prefix conventions:
    # A=Architectural, S=Structural, C=Civil, L=Landscape,
    # E=Electrical, M=Mechanical, P=Plumbing/Hydraulic, F=Fire,
    # DA=Drawing Architectural (some firms), SK=Sketch, DWG=Drawing
    # Format: A01, A-01, A.01, A001, DA-001, SK-001, DWG-001, SP-01
    DRAWING_CODE_RE = re.compile(
        r'\b('
        r'(?:DA|SK|DWG|DOC|REF|RCP|SP|SE|SD|LS|CS|FP|HP|EP|MP)[-.]?\d{2,4}'
        r'|'
        r'[ASLCEMPFBHG][-.]?\d{2,4}'
        r'|'
        r'[ASLCEMPFBHG]{2}[-.]?\d{2,4}'
        r')\b',
    )

    # ── 5. AS 1100 title block field labels ───────────────────────────────────
    # AS 1100.301 mandates specific fields in engineering drawing title blocks.
    # Detecting these confirms we are looking at a formal drawing sheet (not a report).
    TITLE_BLOCK_FIELD_RE = re.compile(
        r'\b('
        r'DRAWN\s+BY|CHECKED\s+BY|APPROVED\s+BY|REVIEWED\s+BY|'
        r'DESIGNED\s+BY|DRAFTED\s+BY|AUTHORISED\s+BY|'
        r'PROJECT\s+(?:NAME|NO\.?|NUMBER|TITLE)|'
        r'DRAWING\s+(?:NO\.?|NUMBER|TITLE|REF(?:ERENCE)?)|'
        r'JOB\s+(?:NO\.?|NUMBER)|'
        r'NOT\s+TO\s+SCALE|NTS|'
        r'DATE\s+OF\s+ISSUE|DATE\s+ISSUED|ISSUE\s+DATE'
        r')\b',
        re.IGNORECASE,
    )

    # ── 6. Technical report / consulting document signals ─────────────────────
    # Report vocabulary from real NSW consulting practice.
    # Covers SEE, EIS, geotechnical, acoustic, heritage, bushfire, arborist,
    # traffic, stormwater, biodiversity — the standard DA accompaniment set.
    TECHNICAL_REPORT_RE = re.compile(
        r'\b('
        r'EXECUTIVE\s+SUMMARY|TABLE\s+OF\s+CONTENTS|'
        r'PREPARED\s+(?:FOR|BY)|PREPARED\s+ON\s+BEHALF\s+OF|ISSUED\s+(?:FOR|BY)|'
        r'REPORT\s+(?:NO\.?|NUMBER|DATE|TITLE|REV(?:ISION)?)|'
        r'DOCUMENT\s+(?:NO\.?|NUMBER|CONTROL|HISTORY|STATUS|REV(?:ISION)?)|'
        r'REVISION\s+HISTORY|AMENDMENT\s+REGISTER|VERSION\s+CONTROL|ISSUE\s+REGISTER|'
        r'CONCLUSION[S]?|RECOMMENDATION[S]?|FINDING[S]?|LIMITATION[S]?|'
        # NSW-specific report types from DA lodgement checklists
        r'STATEMENT\s+OF\s+ENVIRONMENTAL\s+EFFECTS?|SEE\b|'
        r'ENVIRONMENTAL\s+IMPACT\s+STATEMENT|EIS\b|'
        r'REVIEW\s+OF\s+ENVIRONMENTAL\s+FACTORS?|REF\b|'
        r'HERITAGE\s+IMPACT\s+STATEMENT|STATEMENT\s+OF\s+HERITAGE\s+IMPACT|'
        r'CLAUSE\s+4\.6\s+(?:STATEMENT|VARIATION\s+REQUEST|JUSTIFICATION)|'
        r'DESIGN\s+VERIFICATION\s+STATEMENT|DVS\b|'
        r'BUSHFIRE\s+(?:THREAT|RISK|HAZARD|ATTACK\s+LEVEL)\s+(?:ASSESSMENT|REPORT)|'
        r'BUSH\s+FIRE\s+(?:ASSESSMENT|REPORT|CERTIFICATE)|'
        r'ACOUSTIC\s+(?:IMPACT\s+)?(?:ASSESSMENT|REPORT)|'
        r'TRAFFIC\s+(?:AND\s+PARKING\s+)?(?:IMPACT\s+)?(?:ASSESSMENT|REPORT|STUDY)|'
        r'ARBORIST\s+(?:REPORT|ASSESSMENT)|TREE\s+(?:IMPACT\s+)?(?:ASSESSMENT|REPORT)|'
        r'GEOTECHNICAL\s+(?:INVESTIGATION|REPORT|ASSESSMENT)|'
        r'CONTAMINATION\s+(?:ASSESSMENT|REPORT)|'
        r'PHASE\s+(?:1|I|ONE|2|II|TWO)\s+(?:ESA|ENVIRONMENTAL\s+SITE\s+ASSESSMENT)|'
        r'FLOOD\s+(?:RISK|IMPACT|STUDY|PLANNING)\s+(?:ASSESSMENT|REPORT|LEVEL\s+\d)|'
        r'HYDRAULIC\s+(?:ASSESSMENT|REPORT)|'
        r'STORMWATER\s+(?:MANAGEMENT\s+(?:PLAN|REPORT)|CONCEPT\s+PLAN)|'
        r'BIODIVERSITY\s+(?:DEVELOPMENT\s+ASSESSMENT\s+REPORT|BDAR|ASSESSMENT|REPORT)|'
        r'SPECIES\s+IMPACT\s+STATEMENT|SIS\b|'
        r'WASTE\s+MANAGEMENT\s+(?:PLAN|REPORT)|'
        r'ACCESSIBILITY\s+(?:REPORT|ASSESSMENT|REVIEW)|ACCESS\s+REPORT|'
        r'FIRE\s+(?:SAFETY|ENGINEERING)\s+(?:REPORT|ASSESSMENT|STRATEGY)|'
        r'ENERGY\s+(?:EFFICIENCY\s+)?(?:REPORT|ASSESSMENT)|'
        r'SOCIAL\s+IMPACT\s+ASSESSMENT|'
        r'CRIME\s+RISK\s+ASSESSMENT|'
        r'ACID\s+SULFATE\s+SOILS?\s+(?:ASSESSMENT|REPORT)|'
        r'PLAN\s+OF\s+MANAGEMENT|'
        r'QUANTITY\s+SURVEYOR[S]?\s+(?:REPORT|ASSESSMENT)|QS\s+REPORT'
        r')\b',
        re.IGNORECASE,
    )

    # ── 7. Professional credentials ───────────────────────────────────────────
    # Australian engineering/architecture registration credentials and sign-off
    # language. Strong indicator that document is a formal report or certificate.
    PROFESSIONAL_CRED_RE = re.compile(
        r'\b('
        r'CPEng|NER|RPEQ|MIEAust|FIEAust|MEngAust|NPER|Engineers\s+Australia|'
        r'RAIA|LFRAIA|FRAIA|AIA|ArchiCentre|NSW\s+Architect[s]?\s+Reg|'
        r'Registered\s+(?:Architect|Surveyor|Certifier|Design\s+Practitioner|'
        r'Building\s+Practitioner|Professional\s+Engineer)|'
        r'I\s+certify\s+that|I\s+hereby\s+certify|'
        r'Principal\s+Certif(?:ier|ying)|'
        r'Design\s+Compliance\s+Declaration|'
        r'Building\s+Compliance\s+Declaration'
        r')\b',
        re.IGNORECASE,
    )

    # ── 8. Correspondence signals ─────────────────────────────────────────────
    CORRESPONDENCE_RE = re.compile(
        r'\b('
        r'Dear\s+(?:Mr|Ms|Mrs|Dr|A/Prof|Prof|Sir|Madam|\w+)|'
        r'To\s+Whom\s+It\s+May\s+Concern|'
        r'(?:Kind(?:est)?|Warm(?:est)?|Best)\s+Regards?|'
        r'Yours\s+(?:sincerely|faithfully|truly)|'
        r'(?:RE|Re|Subject|Subj)\s*:\s*\S|'
        r'Attention\s*:\s*\S|'
        r'(?:Our|Your|Ref(?:erence)?)\s*(?:No\.?|Ref\.?)?\s*:\s*\S'
        r')\b',
        re.IGNORECASE,
    )

    # ── 9. Calculation sheet signals ──────────────────────────────────────────
    CALCULATION_RE = re.compile(
        r'\b('
        r'CALCULATION[S]?\s+(?:SHEET|BY|CHECK|FOR)|'
        r'CALC(?:ULATION)?[S]?\s+(?:SHEET|BY)|'
        r'DESIGN\s+CALCULATION[S]?|'
        r'STRUCTURAL\s+CALCULATION[S]?|'
        r'HYDRAULIC\s+CALCULATION[S]?|'
        r'GEOTECHNICAL\s+CALCULATION[S]?|'
        r'LOAD\s+(?:CALCULATION[S]?|CASE[S]?|COMBINATION[S]?)|'
        r'factor\s+of\s+safety|F\.?O\.?S\.?|'
        r'kN\/m[2²]|kN\.?m|kN\/m|kPa|MPa|GPa|'   # structural units
        r'L\/s|m[23³²]\/s|m[23³²]\/hr|mm\/hr|'    # hydraulic units
        r'Fy\s*=|f[\'c]\s*=|Es\s*=|fy\s*=|'        # material properties
        r'Dead\s+Load|Live\s+Load|Wind\s+Load|Seismic\s+Load|'
        r'Ultimate\s+(?:Limit\s+)?State|Serviceability\s+(?:Limit\s+)?State|'
        r'ULS|SLS'
        r')\b',
        re.IGNORECASE,
    )

    # ── 10. Specification signals ─────────────────────────────────────────────
    SPECIFICATION_RE = re.compile(
        r'\b('
        r'SPECIFICATION[S]?|'
        r'SCHEDULE\s+OF\s+(?:WORKS?|FINISHES?|RATES?)|'
        r'BILL\s+OF\s+QUANTITIES|BOQ|'
        r'NATIONAL\s+CONSTRUCTION\s+CODE|NCC\s+20\d{2}|'
        r'BUILDING\s+CODE\s+OF\s+AUSTRALIA|BCA\s+20\d{2}|'
        r'\bAS\s*\d{3,4}(?:\.\d+)?(?:[-:]\d{4})?\b|'  # AS 1234, AS 1234.1-2019
        r'DEEMED[\s\-]TO[\s\-]SATISFY|DTS\b|'
        r'PERFORMANCE\s+(?:SOLUTION|REQUIREMENT[S]?)|'
        r'MATERIAL[S]?\s+(?:AND\s+)?(?:METHOD[S]?|SPECIFICATION[S]?)|'
        r'PREAMBLE\s+(?:TO\s+)?(?:TRADE|SPECIFICATION)|'
        r'TRADE\s+SPECIFICATION[S]?'
        r')\b',
        re.IGNORECASE,
    )

    # ── Legacy title block capture (kept for backwards compat) ────────────────
    TITLE_BLOCK_RE = re.compile(
        r'CLIENT\s*:\s*(.+?)(?=PROJECT\s*No|LOT\s*:|$)',
        re.IGNORECASE | re.DOTALL,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PDF Preprocessor
# ─────────────────────────────────────────────────────────────────────────────
class PDFPreprocessor:
    """Converts a PDF into a PreprocessedDocument ready for LLM classification."""

    SUPPORTED_EXTENSION = ".pdf"

    def __init__(self, config: PreprocessorConfig | None = None):
        self.cfg = config or PreprocessorConfig()

    # ── Public entry point ─────────────────────────────────────────────────────
    def preprocess(self, file_path: str | Path) -> PreprocessedDocument:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != self.SUPPORTED_EXTENSION:
            raise ValueError(f"Only .pdf files are supported. Got: '{path.suffix}'")
        logger.info("PDFPreprocessor: starting '%s'", path.name)
        return self._run_pipeline(path)

    # ── Pipeline ───────────────────────────────────────────────────────────────
    def _run_pipeline(self, path: Path) -> PreprocessedDocument:
        """
        Two-pass pipeline to avoid rendering every page for failed OCR attempts.

        Pass 1 — fast quality scan: read native text from all pages, score each.
                  Takes ~0.3s for any PDF. No image rendering. No Tesseract.
        Decision — if >50% pages score below threshold → is_scanned=True.
                   Skip per-page OCR for the entire document.
        Pass 2 — full extraction per page with correct source decision.
        Vision  — always render 4 representative pages at 200 DPI.
        """
        page_results: list[PageExtractionResult] = []

        with pdfplumber.open(str(path)) as pdf:
            total_pages = len(pdf.pages)
            logger.info("Total pages: %d", total_pages)

            # Pass 1: quality scan
            quality_scores: list[float] = [
                self._text_quality(page.extract_text(layout=False) or "")
                for page in pdf.pages
            ]
            bad_count    = sum(1 for q in quality_scores if q < self.cfg.OCR_QUALITY_THRESHOLD)
            bad_fraction = bad_count / total_pages
            is_scanned   = bad_fraction > self.cfg.SCANNED_DOC_THRESHOLD

            if is_scanned:
                logger.info(
                    "Scanned/image PDF detected (%.0f%% poor-quality pages). "
                    "Skipping per-page OCR — relying on vision images.",
                    bad_fraction * 100,
                )
            elif not TESSERACT_AVAILABLE and bad_count > 0:
                logger.warning(
                    "%d page(s) have poor native text quality but Tesseract is "
                    "not installed. Those pages will use vision images only.",
                    bad_count,
                )

            # Pass 2: full extraction
            for i, page in enumerate(pdf.pages):
                result = self._extract_page(
                    page        = page,
                    page_num    = i + 1,
                    pdf_path    = path,
                    pre_quality = quality_scores[i],
                    skip_ocr    = is_scanned,
                )
                page_results.append(result)

        # Vision rendering always runs — primary signal for scanned docs
        vision_indices = self._select_vision_pages(total_pages)
        images_b64     = self._render_pages(path, vision_indices)

        global_signals = self._compute_global_signals(
            page_results, total_pages, is_scanned
        )

        logger.info(
            "Preprocessing complete | pages=%d | scanned=%s | tesseract=%s | vision=%s",
            total_pages, is_scanned, TESSERACT_AVAILABLE, vision_indices,
        )

        return PreprocessedDocument(
            file_name             = path.name,
            total_pages           = total_pages,
            supported_natively    = not is_scanned,
            page_summaries        = [self._page_to_dict(r) for r in page_results],
            global_signals        = global_signals,
            page_images_b64       = images_b64,
            rendered_page_indices = vision_indices,
        )

    # ── Page extraction ────────────────────────────────────────────────────────
    def _extract_page(
        self,
        page,
        page_num:    int,
        pdf_path:    Path,
        pre_quality: float,
        skip_ocr:    bool,
    ) -> PageExtractionResult:

        # Layer 1: native text (already quality-scored in pass 1)
        native_text = page.extract_text(layout=False) or ""
        quality     = pre_quality

        # Debug: save raw native text to file for inspection
        self._save_native_text_debug(pdf_path, page_num, native_text)

        # Layer 2: table extraction — finds bordered cells (title blocks, schedules)
        raw_tables    = page.extract_tables(self.cfg.TABLE_SETTINGS)
        table_strings = self._serialise_tables(raw_tables)

        # Layer 3: source decision
        needs_ocr = quality < self.cfg.OCR_QUALITY_THRESHOLD

        if needs_ocr and skip_ocr:
            # Fully scanned doc — never attempt OCR, use vision
            usable_text = ""
            source      = "vision_only"

        elif needs_ocr and not skip_ocr and TESSERACT_AVAILABLE:
            logger.info("Page %d: quality=%.2f — invoking Tesseract OCR", page_num, quality)
            usable_text = self._ocr_page(pdf_path, page_num)
            source      = "ocr"

        elif needs_ocr and not skip_ocr and not TESSERACT_AVAILABLE:
            # Poor native text, Tesseract missing — vision only for this page
            usable_text = ""
            source      = "vision_only"

        elif quality < 0.75 and len(native_text.strip()) < 200 and TESSERACT_AVAILABLE and not skip_ocr:
            # Borderline quality — supplement native text with OCR
            ocr_text    = self._ocr_page(pdf_path, page_num)
            usable_text = native_text + "\n[OCR SUPPLEMENT]\n" + ocr_text
            source      = "hybrid"

        else:
            usable_text = native_text
            source      = "native"

        usable_text = usable_text[: self.cfg.MAX_TEXT_PER_PAGE]

        # Layer 4: signal detection — all 10 NSW-specific patterns
        combined = usable_text + " ".join(table_strings)

        page_labels     = self._extract_labels(combined)
        sheet_numbers   = self._extract_sheet_numbers(combined)
        has_stamp       = bool(self.cfg.AUTHORITY_STAMP_RE.search(combined))
        has_codes       = len(set(self.cfg.DRAWING_CODE_RE.findall(usable_text))) >= 2
        has_title_block = bool(self.cfg.TITLE_BLOCK_FIELD_RE.search(combined))
        has_report_sigs = bool(self.cfg.TECHNICAL_REPORT_RE.search(combined))
        has_cred_sigs   = bool(self.cfg.PROFESSIONAL_CRED_RE.search(combined))
        has_corresp     = bool(self.cfg.CORRESPONDENCE_RE.search(combined))
        has_calcs       = bool(self.cfg.CALCULATION_RE.search(combined))
        has_spec        = bool(self.cfg.SPECIFICATION_RE.search(combined))

        title_match = self.cfg.TITLE_BLOCK_RE.search(usable_text)
        title_block = title_match.group(0)[:120].strip() if title_match else ""

        return PageExtractionResult(
            page_number          = page_num,
            text_source          = source,
            native_quality_score = round(quality, 3),
            usable_text          = usable_text,
            structured_tables    = table_strings,
            page_labels          = page_labels,
            sheet_numbers        = sheet_numbers,
            has_authority_stamp  = has_stamp,
            has_drawing_codes    = has_codes,
            title_block_text     = title_block,
            extra_signals = {
                "has_title_block_fields":    has_title_block,
                "has_technical_report_sigs": has_report_sigs,
                "has_professional_creds":    has_cred_sigs,
                "has_correspondence_sigs":   has_corresp,
                "has_calculation_sigs":      has_calcs,
                "has_specification_sigs":    has_spec,
            },
        )

    # ── Global signals ─────────────────────────────────────────────────────────
    def _compute_global_signals(
        self,
        page_results: list[PageExtractionResult],
        total_pages:  int,
        is_scanned:   bool,
    ) -> dict:
        all_labels, all_sheets = [], []
        for r in page_results:
            all_labels.extend(r.page_labels)
            all_sheets.extend(r.sheet_numbers)

        unique_sheets = sorted(set(all_sheets))
        unique_labels = sorted(set(all_labels))
        sheet_count   = len(unique_sheets)

        # Coordinated sheet set: ≥3 sheets sharing the same total
        coordinated_set = False
        if sheet_count >= 3:
            totals = set()
            for s in unique_sheets:
                m = re.search(r'OF\s+(\d+)', s, re.I)
                if m:
                    totals.add(m.group(1))
            coordinated_set = len(totals) == 1

        has_stamps  = any(r.has_authority_stamp for r in page_results)
        has_codes   = any(r.has_drawing_codes   for r in page_results)
        pages_ocr   = sum(1 for r in page_results if r.text_source in ("ocr", "hybrid"))
        avg_quality = round(
            sum(r.native_quality_score for r in page_results) / max(len(page_results), 1), 3
        )

        # Aggregate all extended signals across all pages
        ext = {
            "has_title_block_fields":    any(r.extra_signals.get("has_title_block_fields")    for r in page_results),
            "has_technical_report_sigs": any(r.extra_signals.get("has_technical_report_sigs") for r in page_results),
            "has_professional_creds":    any(r.extra_signals.get("has_professional_creds")    for r in page_results),
            "has_correspondence_sigs":   any(r.extra_signals.get("has_correspondence_sigs")   for r in page_results),
            "has_calculation_sigs":      any(r.extra_signals.get("has_calculation_sigs")      for r in page_results),
            "has_specification_sigs":    any(r.extra_signals.get("has_specification_sigs")    for r in page_results),
        }

        hints = self._build_hints(
            sheet_count, coordinated_set, has_stamps,
            unique_labels, has_codes, is_scanned, ext,
        )

        return {
            "total_pages":              total_pages,
            "is_scanned_document":      is_scanned,
            "tesseract_available":      TESSERACT_AVAILABLE,
            "distinct_sheet_numbers":   unique_sheets,
            "sheet_count":              sheet_count,
            "coordinated_sheet_set":    coordinated_set,
            "all_page_type_labels":     unique_labels,
            "has_authority_stamp":      has_stamps,
            "has_drawing_sheet_codes":  has_codes,
            "pages_using_ocr":          pages_ocr,
            "avg_native_text_quality":  avg_quality,
            **ext,
            "classification_hints":     hints,
        }

    # ── Hints builder ──────────────────────────────────────────────────────────
    @staticmethod
    def _build_hints(
        sheet_count:       int,
        coordinated_set:   bool,
        has_stamps:        bool,
        labels:            list[str],
        has_drawing_codes: bool,
        is_scanned:        bool,
        ext:               dict,
    ) -> list[str]:
        """
        Translate raw signals into plain-English sentences for the LLM.
        Only ELISIC-04 §3 permitted signals are referenced.
        """
        hints = []
        label_set = {l.upper() for l in labels}

        if is_scanned:
            hints.append(
                "IMPORTANT: Scanned/image PDF detected. Text extraction was limited. "
                "Classification relies primarily on the rendered page images provided."
            )

        # Drawing Set
        if coordinated_set and sheet_count >= 3:
            hints.append(
                f"Document contains {sheet_count} coordinated sheets with consistent "
                f"'N OF {sheet_count}' sheet numbering — strong indicator of a Drawing Set."
            )
        elif sheet_count >= 2:
            hints.append(
                f"{sheet_count} distinct sheet numbers detected — possible multi-sheet drawing package."
            )

        if has_drawing_codes:
            hints.append(
                "Drawing sheet reference codes detected (e.g. A01, S-03, DA-01, SK-002) — "
                "consistent with an architectural or engineering drawing set."
            )

        if ext.get("has_title_block_fields"):
            hints.append(
                "AS 1100 title block fields detected (DRAWN BY, CHECKED BY, ISSUE DATE, etc.) — "
                "confirms formal drawing sheet format, not a report or correspondence."
            )

        drawing_labels = label_set & {
            "FLOOR PLAN", "GROUND FLOOR PLAN", "FIRST FLOOR PLAN", "SECOND FLOOR PLAN",
            "SITE PLAN", "SITE ANALYSIS", "ELEVATION", "ELEVATIONS",
            "NORTH ELEVATION", "SOUTH ELEVATION", "EAST ELEVATION", "WEST ELEVATION",
            "STREET ELEVATION", "SECTION", "SECTIONS", "PERSPECTIVES",
            "SET OUT PLAN", "ROOF PLAN", "DEMOLITION PLAN",
        }
        if drawing_labels:
            hints.append(
                f"Architectural/engineering sheet-type labels found: "
                f"{', '.join(sorted(drawing_labels))} — consistent with a Drawing Set."
            )

        # Authority stamp — requires disambiguation between CC and stamped plans
        if has_stamps:
            hints.append(
                "NSW authority certification language detected — e.g. 'Construction Certificate', "
                "'Complying Development Certificate', 'as determined', certifier licence number, "
                "BASIX certificate, EP&A Act reference. "
                "This indicates EITHER an Approval/Consent document OR a stamped/approved drawing set. "
                "Examine the page images to determine whether this document IS the certificate "
                "itself (Approval/Consent) or approved plans endorsed by a certifier (Drawing Set)."
            )

        if ext.get("has_professional_creds"):
            hints.append(
                "Professional credential language detected (CPEng, RAIA, Registered Certifier, "
                "'I certify that', Design Compliance Declaration) — "
                "consistent with a Certificate / Compliance Document or Technical Report."
            )

        if ext.get("has_technical_report_sigs"):
            hints.append(
                "Technical report vocabulary detected — PREPARED BY / FOR, EXECUTIVE SUMMARY, "
                "CONCLUSIONS, or a NSW report type (SEE, EIS, geotechnical, acoustic, arborist, "
                "heritage, stormwater, bushfire, traffic assessment). "
                "Consistent with a Technical Report or Application Submission."
            )

        if ext.get("has_correspondence_sigs"):
            hints.append(
                "Correspondence language detected (salutation, RE:, Yours sincerely, Attention) — "
                "consistent with Correspondence or Email Correspondence."
            )

        if ext.get("has_calculation_sigs") and not coordinated_set:
            hints.append(
                "Structural/hydraulic calculation language detected (kN, kPa, FOS, ULS, "
                "design calcs) — consistent with a Calculation Sheet if this is the primary content."
            )

        if ext.get("has_specification_sigs") and not coordinated_set:
            hints.append(
                "Specification language detected (NCC, BCA, AS standards, "
                "Schedule of Works, Deemed-to-Satisfy) — consistent with a Specification."
            )

        sched_labels = label_set & {
            "WINDOW AND DOOR SCHEDULE", "SCHEDULE OF FINISHES",
            "COLOUR SCHEDULE", "ROOM SCHEDULE",
        }
        if sched_labels and not coordinated_set:
            hints.append(
                "Schedule labels detected without a coordinated drawing set — "
                "consider Schedule kind if issued as a standalone tabular document."
            )

        return hints

    # ── OCR ─────────────────────────────────────────────────────────────────────
    def _ocr_page(self, pdf_path: Path, page_num: int) -> str:
        try:
            import pytesseract
            imgs = convert_from_path(
                str(pdf_path),
                first_page = page_num,
                last_page  = page_num,
                dpi        = self.cfg.OCR_RENDER_DPI,
            )
            if not imgs:
                return ""
            return pytesseract.image_to_string(imgs[0], config="--psm 6 --oem 3")
        except Exception as e:
            logger.warning("OCR failed on page %d: %s", page_num, e)
            return ""

    # ── Vision rendering ───────────────────────────────────────────────────────
    def _render_pages(self, pdf_path: Path, page_indices: list[int]) -> list[str]:
        """Always runs. For scanned docs this is the primary classification signal."""
        results = []
        for page_num in page_indices:
            try:
                imgs = convert_from_path(
                    str(pdf_path),
                    first_page = page_num,
                    last_page  = page_num,
                    dpi        = self.cfg.IMAGE_RENDER_DPI,
                )
                if imgs:
                    img = self._resize(imgs[0].convert("RGB"))
                    results.append(self._to_b64(img))
                    logger.info("Rendered page %d for vision LLM", page_num)
            except Exception as e:
                logger.warning("Image render failed page %d: %s", page_num, e)
        return results

    def _select_vision_pages(self, total: int) -> list[int]:
        """Cover, first content, mid-body, last page — up to MAX_VISION_PAGES."""
        pages = {1, total}
        if total >= 2:
            pages.add(2)
        if total >= 4:
            pages.add(total // 2)
        return sorted(pages)[: self.cfg.MAX_VISION_PAGES]

    # ── Debug helper ─────────────────────────────────────────────────────────
    def _save_native_text_debug(self, path: Path, page_num: int, text: str) -> None:
        """Save raw pdfplumber native text to a debug file (never crashes pipeline)."""
        try:
            out_dir  = Path(__file__).resolve().parent.parent / "preprocessor_native_text"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{path.stem}_native_text.txt"
            mode = "w" if page_num == 1 else "a"
            with open(out_file, mode, encoding="utf-8") as f:
                if page_num == 1:
                    f.write(f"Source PDF: {path.name}\n{'='*60}\n\n")
                f.write(f"--- Page {page_num} ---\n\n{text}\n\n")
            if page_num == 1:
                logger.debug("Native text debug: %s", out_file)
        except Exception:
            pass

    # ── Table serialisation ────────────────────────────────────────────────────
    def _serialise_tables(self, raw_tables: list) -> list[str]:
        results = []
        for tbl in raw_tables[: self.cfg.MAX_TABLES_PER_PAGE]:
            lines = []
            for row in tbl:
                cells = [str(c).strip() if c else "" for c in row]
                if any(cells):
                    lines.append(" | ".join(cells))
            flat = "\n".join(lines)
            if len(flat.strip()) > 10:
                results.append(flat[: self.cfg.MAX_TABLE_CHARS])
        return results

    # ── Signal helpers ─────────────────────────────────────────────────────────
    def _extract_labels(self, text: str) -> list[str]:
        matches = self.cfg.PAGE_LABEL_RE.findall(text)
        return sorted(set(
            (m[0] if isinstance(m, tuple) else m).upper() for m in matches
        ))

    def _extract_sheet_numbers(self, text: str) -> list[str]:
        matches = self.cfg.SHEET_NUMBER_RE.findall(text)
        out = set()
        for m in matches:
            if isinstance(m, tuple):
                if m[0]:
                    out.add(m[0].upper())
                elif m[1] and m[2]:
                    out.add(f"{m[1]} OF {m[2]}")
            else:
                out.add(str(m).upper())
        return sorted(out)

    # ── Utilities ──────────────────────────────────────────────────────────────
    @staticmethod
    def _text_quality(text: str) -> float:
        if not text or not text.strip():
            return 0.0
        stripped = text.replace(" ", "").replace("\n", "").replace("\t", "")
        if not stripped:
            return 0.0
        return sum(1 for c in stripped if c.isalnum()) / len(stripped)

    def _resize(self, img: Image.Image) -> Image.Image:
        if img.width > self.cfg.IMAGE_MAX_WIDTH_PX:
            ratio = self.cfg.IMAGE_MAX_WIDTH_PX / img.width
            img = img.resize(
                (self.cfg.IMAGE_MAX_WIDTH_PX, int(img.height * ratio)),
                Image.LANCZOS,
            )
        return img

    @staticmethod
    def _to_b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _page_to_dict(r: PageExtractionResult) -> dict:
        return {
            "page":                r.page_number,
            "text_source":         r.text_source,
            "native_quality":      r.native_quality_score,
            "usable_text":         r.usable_text,
            "structured_tables":   r.structured_tables,
            "page_labels":         r.page_labels,
            "sheet_numbers":       r.sheet_numbers,
            "has_authority_stamp": r.has_authority_stamp,
            "has_drawing_codes":   r.has_drawing_codes,
            "title_block_text":    r.title_block_text,
            "extra_signals":       r.extra_signals,
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLI: test OCR on a single page
# python -m ask_trevor_librarian.prompt5.preprocessor <pdf_path> [page_num]
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m ask_trevor_librarian.prompt5.preprocessor <pdf> [page]")
        sys.exit(1)
    pdf_path = Path(sys.argv[1]).resolve()
    page_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}"); sys.exit(1)
    pp  = PDFPreprocessor()
    txt = pp._ocr_page(pdf_path, page_num)
    print(f"OCR page {page_num}:\n{'='*60}\n{txt or '(empty)'}")


if __name__ == "__main__":
    main()
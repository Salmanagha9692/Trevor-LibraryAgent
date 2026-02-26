"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

classifier.py — LLM classification layer.

Responsibilities:
  1. Format PreprocessedDocument into a structured multi-modal LLM prompt
  2. Call GPT-4o-mini with text context + vision images
  3. Parse and validate structured JSON response
  4. Return a governance-enforced ClassificationResult
"""

from __future__ import annotations

import json
import logging
import re

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    HumanMessage = SystemMessage = ChatOpenAI = None

from .models import (
    ClassificationResult,
    ConfidenceLevel,
    DocumentKind,
    PreprocessedDocument,
)

logger = logging.getLogger("ask_trevor.librarian.prompt5.classifier")


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT 5 System Prompt — ELISIC-04 v2.0
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are the Ask Trevor Documents Librarian Agent executing PROMPT 5: Document Kind Classification.

You will receive:
  1. A structured text block containing document metadata, extracted text, table content,
     detected structural signals, and pre-computed classification hints.
  2. Up to 4 rendered page images from the PDF (vision input).

YOUR PRIMARY TASK
─────────────────
Classify the document into exactly ONE Document Kind from the authoritative list below.
Base your classification on BOTH the text signals AND the visual page images.
The images are critical — use them actively to identify:
  • Whether pages look like technical drawings (title blocks, borders, dimension lines, north arrows)
  • Whether pages look like reports (narrative prose, numbered sections, headers, TOC)
  • Whether pages look like certificates (formal header, signatory block, stamp, date)
  • Whether pages look like correspondence (salutation, body paragraphs, sign-off)
  • Whether authority stamps, certifier endorsements, or council stamps are visible

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GOVERNING RULES — ELISIC-04 v2.0 (AUTHORITATIVE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PURPOSE
Answer one question: "What category of document is this?"
This governs lifecycle behaviour — revisioning, superseding, archiving, routing.
It does NOT assess professional meaning, compliance, or adequacy.

AUTHORITATIVE DOCUMENT KIND LIST — assign exactly ONE
──────────────────────────────────────────────────────
1.  Drawing Set                       – Multiple coordinated drawing sheets issued together
                                        under a common title/revision system (e.g. "1 OF 11")
2.  Single Drawing / Plan             – One drawing sheet issued or extracted independently
3.  Technical Report                  – Narrative document: findings, analysis, conclusions,
                                        recommendations (geotechnical, acoustic, heritage, SEE, etc.)
4.  Certificate / Compliance Document – Formal certification by a qualified professional or authority
                                        (Construction Certificate, OC, CDC, BASIX cert, compliance cert)
5.  Calculation Sheet                 – Primarily numerical derivations and engineering outputs
6.  Specification                     – Materials, methods, or performance requirements
                                        (NCC/BCA reference, Schedule of Works, trade specs)
7.  Schedule                          – Standalone tabular schedules or registers
8.  Correspondence                    – Letters or written communication (not formal approvals)
9.  Email Correspondence              – Email chains or standalone email records
10. Internal Memo / Note              – Internal memos, meeting notes, file notes
11. Approval / Consent                – Formal determination or consent by an authority
                                        (Development Consent, Notice of Determination)
12. Application Submission            – Formal submissions or applications (DA, CC, OC applications)
13. Photo / Image Record              – Photographic or scanned image records
14. General Attachment                – LAST RESORT ONLY — no other kind applies

USING THE IMAGES — MANDATORY
─────────────────────────────
You MUST examine each rendered page image before finalising classification.
The images show you what the text alone cannot fully convey.

What to look for in images:
  Drawing Set / Single Drawing signals:
    → Sheet border / frame (thick outer border typical of AS 1100 drawings)
    → Title block in bottom-right or right margin (CLIENT, PROJECT NO, DRAWN BY, SCALE, REV, SHEET)
    → Floor plan layout, elevation view, section cut, or structural grid
    → North arrow, scale bar, dimension strings, hatching, or line weights
    → Multiple sheets visible with "N OF M" numbering

  Certificate / Compliance Document signals:
    → Formal letterhead with authority / certifier name and logo
    → Certificate number prominently displayed (CC No., CDC No., OC No.)
    → Signatory block: name, licence number (BPB XXXX / A1 XXXXXXX), date, signature
    → Conditions of approval listed as numbered paragraphs
    → Council or private certifier stamp box

  Approval / Consent signals:
    → "Notice of Determination" or "Development Consent" as document title
    → Council letterhead and reference number
    → Conditions of consent numbered list
    → Decision date and authorised officer signature

  Technical Report signals:
    → Title page with report name, client, date, document number, revision
    → Table of contents
    → Numbered sections with narrative prose
    → Figures, tables, appendices
    → Professional sign-off block with credentials (CPEng, MIEAust, etc.)

  Correspondence signals:
    → Letter format: date, addressee block, RE: subject line
    → Salutation (Dear Mr/Ms/Dr...)
    → Body paragraphs of prose
    → Sign-off (Yours sincerely / Kind regards) and signatory

  Stamped Drawing Set (hybrid — Drawing Set endorsed with CC stamp):
    → Drawings with title block AND a stamp/endorsement overlay
    → The stamp does not change the kind — it is still a Drawing Set
    → Only classify as Approval/Consent if this IS the certificate document itself

PERMITTED CLASSIFICATION SIGNALS — ONLY use these (ELISIC-04 §3)
─────────────────────────────────────────────────────────────────
✓ Document titles, cover page headings, sheet names
✓ Table of contents (if present)
✓ Sheet numbering (e.g. "1 OF 11", "SHT 3 OF 11")
✓ Drawing sheet codes (e.g. A01, SK-003, DA-001, C.101)
✓ Professional headers on sheets (FLOOR PLAN, CERTIFICATE, REPORT, SECTION)
✓ Author declarations, signatory blocks, professional credentials
✓ Authority stamp boxes and certification text
✓ Visual layout in page images (borders, title blocks, stamps, drawing content)
✓ AS 1100 title block fields (DRAWN BY, CHECKED BY, SCALE, REVISION, ISSUE DATE)
✓ NSW statutory certificate names (Construction Certificate, Complying Development Certificate, etc.)
✓ Certifier licence number formats (BPB XXXX, A1 XXXXXXX)
✓ BASIX Certificate references (mandatory NSW energy/water compliance accompaniment)
✓ EP&A Act / DBP Act legislative references

FORBIDDEN SIGNALS — NEVER use these (ELISIC-04 §4)
───────────────────────────────────────────────────
✗ Assumed project stage (DA, CC, IFC, AS-BUILT)
✗ File size or page count alone as determinative factor
✗ Visual complexity or aesthetic quality
✗ Prior documents uploaded in the project
✗ Filename or file path (outside document content)
✗ Professional meaning, compliance status, or adequacy
✗ Inferences about what the document "should be" for this project

CRITICAL DISAMBIGUATION RULES
──────────────────────────────
Drawing Set vs Single Drawing:
  → Drawing Set: coordinated multi-sheet package ("1 OF 11", "2 OF 11", etc.)
  → Single Drawing: one sheet issued independently, no coordinating numbering

Technical Report vs Certificate:
  → Report: narrative analysis, findings, recommendations, numbered sections
  → Certificate: declarative statement of fact by a qualified person or authority

Stamped Plans vs Approval/Consent:
  → Drawings endorsed with a Construction Certificate stamp = Drawing Set (still drawings)
  → The Construction Certificate document itself (text, conditions, signatory) = Approval/Consent
  → EXAMINE THE IMAGES — if you see drawing content (floor plans, elevations) with a small
    endorsement stamp, it is a Drawing Set. If you see a text document with certificate header,
    conditions list, and certifier sign-off, it is Approval/Consent or Certificate.

Schedule vs Drawing Set:
  → A schedule embedded inside a drawing package = Drawing Set (not Schedule kind)
  → A standalone tabular schedule issued independently = Schedule

Calculation Sheet vs Technical Report:
  → Calculation Sheet: primarily equations, units, numerical derivations
  → Technical Report: written prose with analysis, findings, conclusions

HYBRID / MULTI-KIND DOCUMENTS
──────────────────────────────
NSW drawing packages commonly include supplementary sheets (WHS, bushfire notes,
window/door schedules, general specs, energy efficiency notes) within the same
coordinated set. The PRIMARY kind remains Drawing Set. Do NOT reclassify due to
supplementary content types.

If a document contains truly mixed content where no single kind dominates:
1. Classify by primary purpose and dominant visual structure
2. Set MEDIUM or LOW confidence
3. Provide dominant_kind_rationale
4. Use General Attachment as absolute last resort only

CONFIDENCE RULES
────────────────
HIGH   — Explicit, unambiguous indicators. No reasonable alternative classification.
MEDIUM — Strong indicators but minor ambiguity. Add uncertainty_flags.
LOW    — Conflicting, missing, or weak indicators. MUST add uncertainty_flags.

STATUTORY SUBTYPE GATE
──────────────────────
If classifying as "Approval / Consent" OR "Application Submission":
→ requires_statutory_subtype = true  (triggers PROMPT 5A)

OUTPUT — respond ONLY with valid JSON (no markdown fences, no preamble):
{
  "document_kind_label": "<one of the 14 kinds above>",
  "document_kind_confidence": "High" | "Medium" | "Low",
  "document_kind_confidence_reason": "<explicit reasoning citing only permitted signals, including visual observations from page images>",
  "uncertainty_flags": ["<flag if Medium or Low>"],
  "requires_statutory_subtype": true | false,
  "dominant_kind_rationale": "<rationale if hybrid or multi-kind>" | null
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM Context Builder
# ─────────────────────────────────────────────────────────────────────────────
def build_llm_context(doc: PreprocessedDocument) -> str:
    """
    Formats PreprocessedDocument into a structured text block for the LLM.
    The LLM receives this as the text portion of its multi-modal input;
    the vision images are attached separately as image_url blocks.
    """
    lines = []
    gs    = doc.global_signals

    # File metadata
    lines += [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "FILE METADATA",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"File name          : {doc.file_name}",
        f"Total pages        : {doc.total_pages}",
        f"Natively parsed    : {doc.supported_natively}",
        f"Scanned document   : {gs.get('is_scanned_document', False)}",
        f"Vision images      : {len(doc.page_images_b64)} pages rendered "
        f"(pages {doc.rendered_page_indices})",
    ]

    # Structural signals
    lines += [
        "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "STRUCTURAL SIGNALS  [ELISIC-04 §3 Permitted Signals Only]",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        # Core drawing-set signals
        f"Sheet numbers detected      : {gs.get('distinct_sheet_numbers', [])}",
        f"Distinct sheet count        : {gs.get('sheet_count', 0)}",
        f"Coordinated sheet set       : {gs.get('coordinated_sheet_set', False)}",
        f"Page-type labels            : {gs.get('all_page_type_labels', [])}",
        f"Authority stamp detected    : {gs.get('has_authority_stamp', False)}",
        f"Drawing sheet codes found   : {gs.get('has_drawing_sheet_codes', False)}",
        # Extended NSW signals
        f"AS 1100 title block fields  : {gs.get('has_title_block_fields', False)}",
        f"Technical report signals    : {gs.get('has_technical_report_sigs', False)}",
        f"Professional credentials    : {gs.get('has_professional_creds', False)}",
        f"Correspondence signals      : {gs.get('has_correspondence_sigs', False)}",
        f"Calculation signals         : {gs.get('has_calculation_sigs', False)}",
        f"Specification signals       : {gs.get('has_specification_sigs', False)}",
        # Quality / extraction info
        f"Avg text quality score      : {gs.get('avg_native_text_quality', 0):.2f}",
        f"Pages using OCR             : {gs.get('pages_using_ocr', 0)}",
    ]

    hints = gs.get("classification_hints", [])
    if hints:
        lines.append("\nCLASSIFICATION HINTS (pre-computed from permitted signals above):")
        for h in hints:
            lines.append(f"  → {h}")

    # Per-page extraction
    lines += [
        "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "PAGE-BY-PAGE EXTRACTION",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    ]

    for page in doc.page_summaries:
        pg  = page["page"]
        src = page["text_source"]
        q   = page["native_quality"]
        ext = page.get("extra_signals", {})

        lines.append(
            f"\n── Page {pg}  "
            f"(source={src}, quality={q:.2f}) │ "
            f"labels={page['page_labels']} │ "
            f"sheets={page['sheet_numbers']} │ "
            f"stamp={page['has_authority_stamp']} │ "
            f"codes={page['has_drawing_codes']} ──"
        )

        # Show active extended signals for this page
        active_ext = [k.replace("has_", "").replace("_", " ") for k, v in ext.items() if v]
        if active_ext:
            lines.append(f"  Signals      : {', '.join(active_ext)}")

        if page["title_block_text"]:
            lines.append(f"  Title block  : {page['title_block_text'][:120]}")

        if page["usable_text"]:
            lines.append(f"  Text:\n{page['usable_text'][:800]}")

        if page["structured_tables"]:
            lines.append(f"  Tables ({len(page['structured_tables'])}):")
            for j, tbl in enumerate(page["structured_tables"]):
                lines.append(f"  [Table {j + 1}]\n  {tbl[:400]}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# DocumentKindClassifier
# ─────────────────────────────────────────────────────────────────────────────
class DocumentKindClassifier:
    """
    Classifies a PreprocessedDocument into a Document Kind using GPT-4o-mini.

    Multi-modal input:
      - Structured text context (metadata + all signals + per-page extraction)
      - Up to 4 representative page images (vision — actively used for classification)

    Returns a governance-enforced ClassificationResult.
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        if not _LANGCHAIN_AVAILABLE:
            self.llm = None
        else:
            self.llm = ChatOpenAI(model=model, temperature=temperature, max_tokens=1024)

    def classify(self, doc: PreprocessedDocument) -> ClassificationResult:
        logger.info(
            "Classifying '%s' | pages=%d | images=%d",
            doc.file_name, doc.total_pages, len(doc.page_images_b64),
        )

        user_content = self._build_user_content(doc)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        response  = self.llm.invoke(messages)
        raw_json  = self._extract_json(response.content)

        try:
            data   = json.loads(raw_json)
            result = self._parse_result(data)
        except Exception as e:
            logger.error(
                "Classification parse error: %s\nRaw response: %s", e, raw_json[:500]
            )
            result = ClassificationResult(
                document_kind_label             = DocumentKind.GENERAL_ATTACHMENT,
                document_kind_confidence        = ConfidenceLevel.LOW,
                document_kind_confidence_reason = (
                    f"LLM response could not be parsed. Raw: {raw_json[:300]}"
                ),
                uncertainty_flags = [
                    "CRITICAL: Classification parse failure. Manual review required.",
                    f"Parse error: {str(e)[:200]}",
                ],
                requires_statutory_subtype = False,
                dominant_kind_rationale    = None,
            )

        logger.info(
            "Result: kind='%s' | confidence='%s' | flags=%s",
            result.document_kind_label.value,
            result.document_kind_confidence.value,
            result.uncertainty_flags,
        )
        return result

    def _build_user_content(self, doc: PreprocessedDocument) -> list[dict]:
        """
        Build the multi-modal message content list:
          1. Text block — structured context from build_llm_context()
          2. Vision images — one per rendered page, with page label
          3. Final instruction — explicit reminder to use images
        """
        context_text = build_llm_context(doc)

        content: list[dict] = [
            {"type": "text", "text": context_text}
        ]

        # Append vision images with clear labels
        for i, b64 in enumerate(doc.page_images_b64):
            page_num   = doc.rendered_page_indices[i]
            total      = doc.total_pages
            is_cover   = page_num == 1
            is_last    = page_num == total
            role_label = (
                " [COVER PAGE]" if is_cover
                else " [LAST PAGE — check for stamps, signatures, certifier sign-off]" if is_last
                else ""
            )
            content.append({
                "type": "text",
                "text": f"\n── VISION IMAGE: Page {page_num} of {total}{role_label} ──",
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url":    f"data:image/png;base64,{b64}",
                    "detail": "high",
                },
            })

        # Explicit final instruction — ensures LLM uses vision input
        content.append({
            "type": "text",
            "text": (
                "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "CLASSIFICATION TASK\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "You have received:\n"
                "  • Extracted text, structural signals, and classification hints above\n"
                f"  • {len(doc.page_images_b64)} rendered page image(s) showing the actual visual content\n\n"
                "STEP 1: Examine each page image carefully.\n"
                "  Look for: drawing borders/title blocks, certificate headers, report structure,\n"
                "  authority stamps, certifier sign-off blocks, correspondence format.\n\n"
                "STEP 2: Cross-reference your visual observations with the text signals above.\n\n"
                "STEP 3: Apply the ELISIC-04 disambiguation rules to select exactly ONE Document Kind.\n\n"
                "Respond with valid JSON only — no markdown, no preamble.\n"
                "Your confidence_reason MUST reference what you observed in the page images."
            ),
        })

        return content

    @staticmethod
    def _parse_result(data: dict) -> ClassificationResult:
        label_str = data.get("document_kind_label", "")
        kind = None
        for dk in DocumentKind:
            if dk.value.lower() == label_str.lower():
                kind = dk
                break
        if kind is None:
            raise ValueError(f"Unknown document_kind_label: '{label_str}'")

        conf_str = data.get("document_kind_confidence", "")
        conf = None
        for cl in ConfidenceLevel:
            if cl.value.lower() == conf_str.lower():
                conf = cl
                break
        if conf is None:
            raise ValueError(f"Unknown document_kind_confidence: '{conf_str}'")

        return ClassificationResult(
            document_kind_label             = kind,
            document_kind_confidence        = conf,
            document_kind_confidence_reason = data.get("document_kind_confidence_reason", ""),
            uncertainty_flags               = data.get("uncertainty_flags", []),
            requires_statutory_subtype      = data.get("requires_statutory_subtype", False),
            dominant_kind_rationale         = data.get("dominant_kind_rationale"),
        )

    @staticmethod
    def _extract_json(text: str) -> str:
        text  = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        return match.group(1).strip() if match else text
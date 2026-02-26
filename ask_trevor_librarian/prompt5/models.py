"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

models.py — Shared enums, data classes, and the ClassificationResult.
All types used across the pipeline are defined here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger("ask_trevor.librarian.prompt5.models")


# ─────────────────────────────────────────────────────────────────────────────
# ELISIC-04 v2.0 — Authoritative Document Kind Enum
# Source: ELISIC-04 v1.0 §2 + v2.0 §3 (merged authoritative list)
# ─────────────────────────────────────────────────────────────────────────────
class DocumentKind(str, Enum):
    """
    Authoritative Document Kind taxonomy per ELISIC-04 v2.0.
    Exactly ONE value must be assigned per document.
    """
    DRAWING_SET            = "Drawing Set"
    SINGLE_DRAWING_PLAN    = "Single Drawing / Plan"
    TECHNICAL_REPORT       = "Technical Report"
    CERTIFICATE            = "Certificate / Compliance Document"
    CALCULATION_SHEET      = "Calculation Sheet"
    SPECIFICATION          = "Specification"
    SCHEDULE               = "Schedule"
    CORRESPONDENCE         = "Correspondence"
    EMAIL_CORRESPONDENCE   = "Email Correspondence"
    INTERNAL_MEMO          = "Internal Memo / Note"
    APPROVAL_CONSENT       = "Approval / Consent"
    APPLICATION_SUBMISSION = "Application Submission"
    PHOTO_IMAGE            = "Photo / Image Record"
    GENERAL_ATTACHMENT     = "General Attachment"   # Last resort only


class ConfidenceLevel(str, Enum):
    HIGH   = "High"    # Clear, unambiguous structural indicators
    MEDIUM = "Medium"  # Strong indicators with minor ambiguity
    LOW    = "Low"     # Conflicting or weak indicators — must flag


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PageExtractionResult:
    """Extraction result for a single PDF page."""
    page_number:          int           # 1-indexed
    text_source:          str           # "native" | "ocr" | "hybrid" | "vision_only"
    native_quality_score: float         # 0-1 alphanum ratio
    usable_text:          str           # Best available plain text
    structured_tables:    list[str]     # Pipe-delimited table strings
    page_labels:          list[str]     # e.g. ["FLOOR PLAN", "SCHEDULE"]
    sheet_numbers:        list[str]     # e.g. ["4 OF 11"]
    has_authority_stamp:  bool          # CC/DA stamp detected
    has_drawing_codes:    bool          # Sheet codes like A01, SK-003
    title_block_text:     str           # Extracted title block content
    extra_signals:        dict = field(default_factory=dict)  # NSW-specific extended signals


@dataclass
class PreprocessedDocument:
    """
    Fully extracted PDF representation passed to the LLM classifier.
    ELISIC-04 §3 compliant — all signals are document-intrinsic.
    """
    file_name:             str
    total_pages:           int
    supported_natively:    bool          # False = image PDF, OCR was used
    page_summaries:        list[dict]    # Per-page serialisable data
    global_signals:        dict          # Cross-page structural signals
    page_images_b64:       list[str]     # Base64 PNG per selected page
    rendered_page_indices: list[int]     # Which pages were rendered (1-indexed)

    def to_summary_dict(self) -> dict:
        """Returns a dict safe to log (without raw image bytes)."""
        return {
            "file_name":             self.file_name,
            "total_pages":           self.total_pages,
            "supported_natively":    self.supported_natively,
            "rendered_pages":        self.rendered_page_indices,
            "images_captured":       len(self.page_images_b64),
            "global_signals":        self.global_signals,
        }


# ─────────────────────────────────────────────────────────────────────────────
# ELISIC-04 §7 — Classification Output
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ClassificationResult:
    """
    Authoritative classification output per ELISIC-04 v2.0 §7.
    All fields are mandatory. Governance rules are enforced in __post_init__.
    """
    document_kind_label:             DocumentKind
    document_kind_confidence:        ConfidenceLevel
    document_kind_confidence_reason: str
    uncertainty_flags:               list[str] = field(default_factory=list)
    requires_statutory_subtype:      bool = False
    dominant_kind_rationale:         str | None = None

    def __post_init__(self):
        self._enforce_governance_rules()

    def _enforce_governance_rules(self):
        """
        Enforces ELISIC-04 governance rules at instantiation time.
        These rules cannot be bypassed regardless of LLM output.
        """
        # Rule 1: LOW confidence MUST produce uncertainty flags
        if self.document_kind_confidence == ConfidenceLevel.LOW:
            if not self.uncertainty_flags:
                self.uncertainty_flags.append(
                    "GOVERNANCE: LOW confidence set without flags — "
                    "auto-flagged for mandatory review per ELISIC-04 §7."
                )

        # Rule 2: Statutory subtype gate (ELISIC-04 v2.0 §5)
        statutory_kinds = {
            DocumentKind.APPROVAL_CONSENT,
            DocumentKind.APPLICATION_SUBMISSION,
        }
        if self.document_kind_label in statutory_kinds:
            self.requires_statutory_subtype = True

        # Rule 3: Fallback kind cannot carry HIGH confidence
        if (
            self.document_kind_label == DocumentKind.GENERAL_ATTACHMENT
            and self.document_kind_confidence == ConfidenceLevel.HIGH
        ):
            self.document_kind_confidence = ConfidenceLevel.MEDIUM
            self.uncertainty_flags.append(
                "GOVERNANCE: General Attachment auto-downgraded to MEDIUM — "
                "fallback kind cannot carry HIGH confidence per ELISIC-04 §6."
            )

    def to_dict(self) -> dict:
        return {
            "document_kind_label":             self.document_kind_label.value,
            "document_kind_confidence":        self.document_kind_confidence.value,
            "document_kind_confidence_reason": self.document_kind_confidence_reason,
            "uncertainty_flags":               self.uncertainty_flags,
            "requires_statutory_subtype":      self.requires_statutory_subtype,
            "dominant_kind_rationale":         self.dominant_kind_rationale,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
"""
Ask Trevor – PROMPT 5: Document Kind Classification
Public interface for the prompt5 implementation.
"""

from .agent import DocumentsLibrarianAgent, build_langchain_agent, classify_pdf_document_kind, preprocess_pdf
from .models import ClassificationResult, ConfidenceLevel, DocumentKind, PreprocessedDocument

__all__ = [
    "DocumentsLibrarianAgent",
    "ClassificationResult",
    "ConfidenceLevel",
    "DocumentKind",
    "PreprocessedDocument",
    "build_langchain_agent",
    "classify_pdf_document_kind",
    "preprocess_pdf",
]

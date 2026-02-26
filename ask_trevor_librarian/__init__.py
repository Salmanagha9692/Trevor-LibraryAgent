"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

Package root. Exposes the main public API.
"""

from ask_trevor_librarian.prompt5 import (
    DocumentsLibrarianAgent,
    ClassificationResult,
    ConfidenceLevel,
    DocumentKind,
)

__all__ = [
    "DocumentsLibrarianAgent",
    "ClassificationResult",
    "ConfidenceLevel",
    "DocumentKind",
]

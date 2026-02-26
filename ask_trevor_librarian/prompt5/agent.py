"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

agent.py — Main orchestrator and LangChain tool definitions.

This is the primary public interface. Everything else (preprocessor, classifier,
models) is an internal implementation detail.

Usage:
    from ask_trevor_librarian.prompt5.agent import DocumentsLibrarianAgent

    agent  = DocumentsLibrarianAgent()
    result = agent.classify("/path/to/document.pdf")

    print(result.document_kind_label.value)   # e.g. "Drawing Set"
    print(result.document_kind_confidence.value)  # e.g. "High"
"""

from __future__ import annotations

import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# LangChain is optional — only required for the @tool decorators and build_langchain_agent()
# Core DocumentsLibrarianAgent.classify() works without langchain installed.
try:
    from langchain.tools import tool as _lc_tool
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    def _lc_tool(func): return func  # no-op stub

tool = _lc_tool

from .classifier import DocumentKindClassifier
from .models import ClassificationResult, ConfidenceLevel, DocumentKind
from .preprocessor import PDFPreprocessor

logger = logging.getLogger("ask_trevor.librarian.prompt5.agent")


# ─────────────────────────────────────────────────────────────────────────────
# DocumentsLibrarianAgent — PROMPT 5 Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
class DocumentsLibrarianAgent:
    """
    Ask Trevor – Documents Librarian Agent
    PROMPT 5: Document Kind Classification (PDF only)

    Execution order per ELISIC-04 v2.0:
      ELISIC-02 → Precondition gate (file exists, is PDF)
      ELISIC-04 → Preprocess (PDFPreprocessor)
      ELISIC-04 → Classify   (DocumentKindClassifier → GPT-4o-mini)
      ELISIC-04 → Lifecycle gate logging
      → Hand off to ELISIC-05 (Document Register) if confidence ≥ MEDIUM
    """

    def __init__(
        self,
        model:       str   = "gpt-4o-mini",
        temperature: float = 0.0,
    ):
        self.preprocessor = PDFPreprocessor()
        self.classifier   = DocumentKindClassifier(model=model, temperature=temperature)

    def classify(self, file_path: str | Path) -> ClassificationResult:
        """
        Classify the Document Kind of a PDF file.

        Args:
            file_path: Absolute or relative path to a .pdf file.

        Returns:
            ClassificationResult with all ELISIC-04 §7 required fields.

        Raises:
            FileNotFoundError: File does not exist.
            ValueError:        File is not a PDF.
        """
        path = Path(file_path)

        # ELISIC-02 Precondition gate
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Only PDF files are supported. Received: '{path.suffix}'"
            )

        logger.info("═══ PROMPT 5 START: %s ═══", path.name)

        # Step 1 — Preprocess
        doc    = self.preprocessor.preprocess(path)

        # Step 2 — Classify
        result = self.classifier.classify(doc)

        # Step 3 — Post-classification governance logging
        self._lifecycle_gate(result)

        logger.info("═══ PROMPT 5 COMPLETE: kind='%s' confidence='%s' ═══",
                    result.document_kind_label.value,
                    result.document_kind_confidence.value)

        return result

    def _lifecycle_gate(self, result: ClassificationResult) -> None:
        """
        Log required downstream actions based on classification result.
        Does not make any routing decisions — that is the caller's responsibility.
        """
        if result.document_kind_confidence == ConfidenceLevel.LOW:
            logger.warning(
                "ELISIC-04 GATE: LOW confidence for kind='%s'. "
                "Manual review REQUIRED before ELISIC-05 (Document Register). "
                "Flags: %s",
                result.document_kind_label.value,
                result.uncertainty_flags,
            )

        if result.requires_statutory_subtype:
            logger.info(
                "ELISIC-04 §5 GATE: PROMPT 5A (Statutory Subtype Classification) "
                "MUST execute next for kind='%s'.",
                result.document_kind_label.value,
            )

        if result.document_kind_confidence in (ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM):
            logger.info(
                "ELISIC-04 GATE: Confidence acceptable. "
                "Proceeding to ELISIC-05 is permitted."
            )


# ─────────────────────────────────────────────────────────────────────────────
# LangChain Tools
# For use in LangChain agent graphs and multi-agent pipelines (e.g. LangGraph)
# ─────────────────────────────────────────────────────────────────────────────

# Singletons for LangChain tool use — only instantiated if langchain is available
_preprocessor = PDFPreprocessor()
_classifier   = DocumentKindClassifier() if _LANGCHAIN_AVAILABLE else None


@tool
def preprocess_pdf(file_path: str) -> dict:
    """
    ELISIC-04 PROMPT 5 — Step 1: Preprocess PDF.

    Extracts text, tables, and structural signals from a PDF file.
    Returns a summary of the preprocessed content (without raw image bytes).
    Use this tool to inspect what was extracted before classification.

    Args:
        file_path: Absolute path to the .pdf file.

    Returns:
        Dict with file metadata, global signals, and per-page text summaries.
    """
    doc = _preprocessor.preprocess(file_path)
    summary = doc.to_summary_dict()
    summary["page_text_previews"] = [
        {
            "page":    p["page"],
            "source":  p["text_source"],
            "labels":  p["page_labels"],
            "sheets":  p["sheet_numbers"],
            "stamp":   p["has_authority_stamp"],
            "preview": p["usable_text"][:300],
        }
        for p in doc.page_summaries
    ]
    return summary


@tool
def classify_pdf_document_kind(file_path: str) -> dict:
    """
    ELISIC-04 PROMPT 5 — Full Pipeline: Preprocess + Classify PDF Document Kind.

    Runs the complete classification pipeline:
      1. Extracts text, tables, and structural signals from the PDF
      2. Renders up to 4 representative page images for visual analysis
      3. Sends both text context and images to GPT-4o-mini (vision)
      4. Returns a validated ClassificationResult per ELISIC-04 v2.0

    Classification is based ONLY on document-intrinsic signals per ELISIC-04 §3.

    Args:
        file_path: Absolute path to the .pdf file.

    Returns:
        Dict with all ELISIC-04 §7 required output fields:
          - document_kind_label
          - document_kind_confidence
          - document_kind_confidence_reason
          - uncertainty_flags
          - requires_statutory_subtype
          - dominant_kind_rationale
    """
    doc    = _preprocessor.preprocess(file_path)
    result = _classifier.classify(doc)
    return result.to_dict()


# ─────────────────────────────────────────────────────────────────────────────
# LangChain / LangGraph Agent Factory
# ─────────────────────────────────────────────────────────────────────────────
def build_langchain_agent(model: str = "gpt-4o-mini"):
    """
    Build a LangChain agent with PROMPT 5 tools attached.
    Use this for integration into larger LangChain / LangGraph pipelines.

    Exposed tools:
      - preprocess_pdf
      - classify_pdf_document_kind

    Args:
        model: OpenAI model name. Default: "gpt-4o-mini".

    Returns:
        LangChain AgentExecutor ready for invocation.
    """
    from langchain.agents import AgentExecutor, create_openai_tools_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_openai import ChatOpenAI
    from .classifier import SYSTEM_PROMPT

    llm   = ChatOpenAI(model=model, temperature=0)
    tools = [preprocess_pdf, classify_pdf_document_kind]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

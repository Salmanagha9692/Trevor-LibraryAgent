"""
Ask Trevor – Documents Librarian Agent
PROMPT 5: Document Kind Classification

run.py — Command-line entry point and integration example.

This is the file you run or import from your application layer.

CLI usage (from project root, where ask_trevor_librarian/ lives):
    python -m ask_trevor_librarian.run /path/to/document.pdf
    python -m ask_trevor_librarian.run /path/to/document.pdf --json

Integration usage:
    from ask_trevor_librarian.run import classify_pdf

    result = classify_pdf("/path/to/document.pdf")
    if result["document_kind_confidence"] == "Low":
        trigger_manual_review(result)
    elif result["requires_statutory_subtype"]:
        run_prompt_5a(result)
    else:
        proceed_to_elisic_05(result)
"""

import json
import logging
import sys
from pathlib import Path

# When run as script from inside ask_trevor_librarian/, project root is not on path
_run_dir = Path(__file__).resolve().parent
if _run_dir.name == "ask_trevor_librarian" and "ask_trevor_librarian" not in sys.modules:
    _project_root = _run_dir.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

# Configure logging — show INFO and above to stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from ask_trevor_librarian.prompt5 import DocumentsLibrarianAgent, ConfidenceLevel


def classify_pdf(file_path: str, model: str = "gpt-4o-mini") -> dict:
    """
    Classify a PDF document by Document Kind per ELISIC-04 v2.0.

    This is the single function your application layer calls.
    It runs the full pipeline: preprocess → classify → return result.

    Args:
        file_path: Absolute or relative path to a .pdf file.
        model:     OpenAI model. Default "gpt-4o-mini".

    Returns:
        dict with keys:
          document_kind_label             — e.g. "Drawing Set"
          document_kind_confidence        — "High" | "Medium" | "Low"
          document_kind_confidence_reason — LLM reasoning
          uncertainty_flags               — list of flags (empty if HIGH)
          requires_statutory_subtype      — bool, triggers PROMPT 5A
          dominant_kind_rationale         — str or None

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the file is not a .pdf.
    """
    agent  = DocumentsLibrarianAgent(model=model)
    result = agent.classify(file_path)
    return result.to_dict()


def print_result(result: dict, as_json: bool = False) -> None:
    """Pretty-print classification result to stdout."""
    if as_json:
        print(json.dumps(result, indent=2))
        return

    print("\n" + "═" * 60)
    print("PROMPT 5 — Document Kind Classification Result")
    print("═" * 60)
    print(f"  Kind       : {result['document_kind_label']}")
    print(f"  Confidence : {result['document_kind_confidence']}")
    print(f"  Reason     : {result['document_kind_confidence_reason']}")

    if result["uncertainty_flags"]:
        print("\n  ⚠  Uncertainty Flags:")
        for flag in result["uncertainty_flags"]:
            print(f"     • {flag}")

    if result["requires_statutory_subtype"]:
        print("\n  → PROMPT 5A REQUIRED: Statutory Subtype classification must follow.")

    if result["dominant_kind_rationale"]:
        print(f"\n  Hybrid rationale: {result['dominant_kind_rationale']}")

    # Lifecycle gate summary
    print("\n  Lifecycle Gate:")
    conf = result["document_kind_confidence"]
    if conf == "Low":
        print("     ⛔ GATED — Manual review required before ELISIC-05.")
    elif result["requires_statutory_subtype"]:
        print("     → Route to PROMPT 5A (Statutory Subtype) next.")
    else:
        print("     ✅ Clear to proceed to ELISIC-05 (Document Register).")

    print("═" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m ask_trevor_librarian.run <path_to_pdf> [--json]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    as_json  = "--json" in sys.argv

    result = classify_pdf(pdf_path)
    print_result(result, as_json=as_json)

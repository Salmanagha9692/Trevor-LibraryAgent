# Ask Trevor – Documents Librarian Agent
## PROMPT 5: Document Kind Classification
### ELISIC-04 v2.0 Compliant

---

## Overview

This module implements **PROMPT 5** of the Ask Trevor Documents Librarian Agent — the authoritative Document Kind classification layer defined by **ELISIC-04 v2.0**.

> **Core question answered:** *"What category of document is this?"*

Classification governs lifecycle behaviour (revisioning, superseding, archiving) and UI presentation. It does **not** imply professional meaning or compliance.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                Documents Librarian Agent                     │
│                    PROMPT 5 Pipeline                         │
│                                                              │
│  Input File                                                  │
│  (.pdf / .docx / .txt)                                       │
│       │                                                      │
│       ▼                                                      │
│  ┌─────────────────────┐                                     │
│  │  FilePreprocessor   │  • Text extraction (full doc)       │
│  │                     │  • Page rendering → PNG (max 4)     │
│  │  ELISIC-04 §3       │  • Structural heuristics:           │
│  │  Permitted Signals  │    - Sheet number detection         │
│  │  Only               │    - TOC detection                  │
│  └────────┬────────────┘    - Multi-sheet flag               │
│           │                                                  │
│           ▼ PreprocessedDocument                             │
│  ┌─────────────────────┐                                     │
│  │ DocumentKindClassifier│ • GPT-4o-mini (vision)            │
│  │                     │  • ELISIC-04 System Prompt          │
│  │  PROMPT 5 LLM Call  │  • Text + page images (multi-modal) │
│  │                     │  • Structured JSON response         │
│  └────────┬────────────┘                                     │
│           │                                                  │
│           ▼ ClassificationResult (Pydantic validated)        │
│  ┌─────────────────────┐                                     │
│  │  Governance Rules   │  • Fallback kind confidence check   │
│  │  (model_validator)  │  • LOW confidence flag enforcement  │
│  │                     │  • Statutory subtype gate           │
│  └────────┬────────────┘                                     │
│           │                                                  │
│           ▼                                                  │
│     ClassificationResult                                     │
│       ├─ document_kind_label                                 │
│       ├─ document_kind_confidence                            │
│       ├─ document_kind_confidence_reason                     │
│       ├─ uncertainty_flags                                   │
│       ├─ requires_statutory_subtype  → gates PROMPT 5A       │
│       └─ dominant_kind_rationale                             │
│                                                              │
│           ▼ (if confidence ≠ LOW)                            │
│        ELISIC-05: Document Register Creation                 │
└─────────────────────────────────────────────────────────────┘
```

---

## ELISIC-04 Execution Order

| Step       | Module          | Description                         |
|------------|-----------------|-------------------------------------|
| ELISIC-02  | Preconditions   | File exists + supported type        |
| ELISIC-03  | Discipline      | External module (not this layer)    |
| **ELISIC-04** | **PROMPT 5** | **Document Kind Classification** ← |
| PROMPT 5A  | Statutory Sub.  | Triggered if Approval/Application   |
| ELISIC-05  | Register        | Document Register Creation          |

---

## Document Kind Categories (Authoritative — ELISIC-04 v2.0 §3)

| Kind | Description |
|------|-------------|
| Drawing Set | Multiple coordinated drawing sheets issued together |
| Single Drawing / Plan | One sheet extracted or issued independently |
| Technical Report | Narrative: findings, analysis, conclusions |
| Certificate / Compliance Document | Formal certification by qualified professional |
| Calculation Sheet | Numerical derivations and outputs |
| Specification | Materials, methods, performance requirements |
| Schedule | Tabular schedules, registers, spreadsheets |
| Correspondence | Letters, written communication (non-approval) |
| Email Correspondence | Email chains or standalone email records |
| Internal Memo / Note | Internal memos, meeting notes |
| Approval / Consent | Formal approvals, determinations from authority |
| Application Submission | Formal applications to authority |
| Photo / Image Record | Photographic or scanned image records |
| General Attachment | **Last resort fallback only** |

---

## Permitted vs Forbidden Classification Signals

### ✅ Permitted (ELISIC-04 §3)
- Document titles and cover pages
- Table of contents
- Drawing sheet numbering (e.g. A01–A10)
- Professional headers ("Report", "Certificate", "Memo")
- Author declarations and signatory blocks
- Visual structure observable in page images

### ❌ Forbidden (ELISIC-04 §4)
- Assumed project stage (DA, CC, IFC)
- File size or page count alone
- Visual complexity
- Prior documents in the project
- User-provided filenames

---

## Installation

```bash
pip install -r ask_trevor_librarian/requirements.txt
```

Set your OpenAI API key (e.g. in a `.env` file in the project root or in the environment):

```bash
# .env or export
OPENAI_API_KEY="your-key-here"
```

---

## Running the classifier

### Run `run.py` from the terminal

`run.py` is the main entry point. It takes a **PDF path** and an optional **`--json`** flag.

**Which folder to use**

- Run the commands from the **`ask_trevor_librarian`** folder (the one that contains `run.py`).
- If you cloned or opened the repo at `D:\AskTrevor`, that folder is `D:\AskTrevor\ask_trevor_librarian`.

```
AskTrevor/                    ← project root
└── ask_trevor_librarian/     ← run commands from here
    ├── run.py
    ├── requirements.txt
    └── prompt5/
```

**From the `ask_trevor_librarian` folder:**

```bash
cd ask_trevor_librarian

# Classify a PDF (human-readable output)
python run.py "path/to/your/file.pdf"

# Same, but print result as JSON
python run.py "path/to/your/file.pdf" --json
```

All paths to PDFs in the examples below are **relative to this folder** (or use an absolute path).

**Arguments:**

| Argument      | Required | Description |
|---------------|----------|-------------|
| `path_to_pdf` | Yes      | Path to the PDF file. Can be relative to the current directory or absolute. |
| `--json`      | No       | If present, prints the classification result as JSON instead of formatted text. |

**Examples:**

```bash
(From FOLDER = ask_trevor_librarian)
# PDF in the same folder as run.py
python run.py "council_doc.PDF"

# PDF in a subfolder
python run.py "documents/report.pdf"

# Absolute path (Windows)
python run.py "D:\Docs\myfile.pdf"

# Output as JSON
python run.py "test.pdf" --json
```

**From the project root** (e.g. `D:\AskTrevor`): use the module form so Python finds the package. Paths are relative to the current directory.

```bash
cd D:\AskTrevor
python -m ask_trevor_librarian.run path/to/file.pdf
python -m ask_trevor_librarian.run path/to/file.pdf --json
```

---

## Usage from Python

### Direct classification
```python
from ask_trevor_librarian import DocumentsLibrarianAgent

agent  = DocumentsLibrarianAgent(model="gpt-4o-mini")
result = agent.classify("/path/to/document.pdf")

print(result.document_kind_label.value)       # e.g. "Technical Report"
print(result.document_kind_confidence.value)  # e.g. "High"
print(result.uncertainty_flags)               # e.g. []
```

### With lifecycle gate
```python
from ask_trevor_librarian import ConfidenceLevel, DocumentsLibrarianAgent

agent  = DocumentsLibrarianAgent()
result = agent.classify("/path/to/document.pdf")

if result.document_kind_confidence == ConfidenceLevel.LOW:
    # Pause before ELISIC-05 — manual review required
    trigger_review_workflow(result)
elif result.requires_statutory_subtype:
    # Route to PROMPT 5A
    run_statutory_subtype_classification(result)
else:
    # Proceed to ELISIC-05
    create_document_register(result)
```

### Call the same logic as `run.py` from code
```python
from ask_trevor_librarian.run import classify_pdf

result = classify_pdf("/path/to/document.pdf")  # returns a dict
# result["document_kind_label"], result["document_kind_confidence"], etc.
```

---

## Output Schema (ELISIC-04 v2.0 §7)

```json
{
  "document_kind_label": "Technical Report",
  "document_kind_confidence": "High",
  "document_kind_confidence_reason": "Cover page title reads 'Geotechnical Investigation Report'. Document contains table of contents, executive summary, and recommendations sections consistent with a Technical Report structure.",
  "uncertainty_flags": [],
  "requires_statutory_subtype": false,
  "dominant_kind_rationale": null
}
```

---

## Governance

- **Incorrect Document Kind classification is a CRITICAL SYSTEM ERROR**
- LOW confidence classifications are flagged and gated before ELISIC-05
- All fallback (General Attachment) classifications auto-downgrade from HIGH → MEDIUM confidence
- The agent never interprets technical content, extracts measurements, or assesses compliance
- Classification is document-intrinsic only — no external signals permitted

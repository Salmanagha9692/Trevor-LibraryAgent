"""
Run the preprocessor's OCR test with a PDF path (and optional page) from the command line.
Adds project root to path so you can run from ask_trevor_librarian/ or prompt5/.

  python run_ocr_test.py <path_to_pdf> [page_num]

Examples:
  python run_ocr_test.py council_doc.PDF
  python run_ocr_test.py council_doc.PDF 2
"""
import sys
from pathlib import Path

_run_dir = Path(__file__).resolve().parent
if _run_dir.name == "ask_trevor_librarian" and "ask_trevor_librarian" not in sys.modules:
    _root = _run_dir.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from ask_trevor_librarian.prompt5.preprocessor import main

if __name__ == "__main__":
    main()  # main() reads sys.argv for path and page

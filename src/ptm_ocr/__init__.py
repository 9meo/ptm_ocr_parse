"""
PTM-OCR-Parse: Batch OCR Processing for Thai Documents
using Nemotron 3.5 Parse based models (e.g. iapp/OpenThai2.2-OCR-Markdown)
"""

__version__ = "0.2.0"

from .core import (
    process_single_page,
    process_pdf_file,
    process_folder,
    get_pdf_page_count,
)

__all__ = [
    "__version__",
    "process_single_page",
    "process_pdf_file",
    "process_folder",
    "get_pdf_page_count",
]

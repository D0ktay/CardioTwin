# Security note: This module processes sensitive patient data.
# - Uploaded PDFs and the extracted data are sent to an external LLM API
#   (Gemini) -- this means the data is transmitted to a third-party service.
# - In a production environment: data retention period, encryption, access
#   logs, and KVKK (the Turkish data protection law)/GDPR compliance must be
#   assessed separately (outside the scope of this task).
# - This implementation is a demo/POC; additional work is required to meet
#   production security requirements.
"""
PDF file ingestion layer -- text layer detection, text extraction, and
the fallback strategy for scanned PDFs.

Architectural decision (the assessment requested in step 3): for scanned
PDFs, instead of local OCR (pytesseract+pdf2image), we prefer to give the
file as is (the raw PDF bytes) to Gemini as multimodal input.
Rationale:
  1. Gemini (1.5+ / 2.x generation) can read PDFs directly (including
     scanned ones) -- no separate OCR step is needed.
  2. Beyond the Python package, pytesseract requires a system-level
     Tesseract OCR binary + Poppler for pdf2image -- a dependency that
     makes the installation silently fragile (see the README setup note).
  3. The text output of local OCR risks breaking, through OCR errors, the
     exact match between source_quote and the original sentence (which
     llm_extraction.py enforces); giving the raw image directly to the LLM
     reduces this risk (the LLM reads the image itself, and the
     intermediate OCR source of error disappears).
`ocr_extract_text()` still lives here -- a backup (fallback) path for
cases where there is no access to the Gemini API or native PDF support
fails, not the default.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pdfplumber

# If less text than this number of characters per page is extracted, the
# PDF is considered "probably scanned" (text layer missing/broken).
SCANNED_TEXT_THRESHOLD_CHARS_PER_PAGE = 50

# Simple regexes to capture the dates that appear in the report text --
# this is not left to the LLM; it is additionally verified in the LLM
# extraction (see the llm_extraction.py prompt, item: "also verify the
# Report date").
_DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b"),  # 05.03.2026 / 05/03/2026
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),  # 2026-03-05 (ISO)
]


class FileIngestionError(Exception):
    """Explicit error for a corrupt PDF, unsupported format, empty file, etc."""


@dataclass
class IngestedDocument:
    filename: str
    page_count: int
    extraction_method: str  # "text_layer" | "native_multimodal" | "ocr"
    text: str | None  # populated for text_layer/ocr; None for native_multimodal
    raw_bytes: bytes | None  # populated for native_multimodal/ocr-fallback
    detected_date: date | None
    warnings: list[str] = field(default_factory=list)


def _parse_date_match(match: re.Match, pattern_index: int) -> date | None:
    groups = match.groups()
    try:
        if pattern_index == 0:  # day.month.year
            day, month, year = int(groups[0]), int(groups[1]), int(groups[2])
        else:  # ISO year-month-day
            year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
        return date(year, month, day)
    except ValueError:
        return None


def extract_first_date(text: str) -> date | None:
    """
    Extracts the first date that appears in the text with a regex (not
    left to the LLM -- see the module docstring). Tries more than one
    format and returns the first matching, valid (existing in the
    calendar) date.
    """
    for pattern_index, pattern in enumerate(_DATE_PATTERNS):
        match = pattern.search(text)
        if match:
            parsed = _parse_date_match(match, pattern_index)
            if parsed is not None:
                return parsed
    return None


def extract_text_layer(pdf_path: str) -> tuple[str, int]:
    """
    Extracts the PDF's text layer with pdfplumber.

    Returns: (text, page_count). Raises FileIngestionError for a corrupt/
    unparseable PDF -- it does not silently return empty text.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise FileIngestionError(f"'{pdf_path}': the PDF contains no pages (empty file).")
            text_parts = [page.extract_text() or "" for page in pdf.pages]
            return "\n".join(text_parts), page_count
    except FileIngestionError:
        raise
    except Exception as exc:
        raise FileIngestionError(f"'{pdf_path}' could not be opened/parsed: {exc}") from exc


def is_scanned(text: str, page_count: int,
                threshold_chars_per_page: int = SCANNED_TEXT_THRESHOLD_CHARS_PER_PAGE) -> bool:
    """Considers the PDF 'scanned' if the number of characters per page is below the threshold."""
    if page_count == 0:
        return True
    return (len(text) / page_count) < threshold_chars_per_page


def ocr_extract_text(pdf_path: str) -> str:
    """
    Backup path -- kicks in when Gemini's native PDF support cannot be
    used. Uses pytesseract (requires the Tesseract OCR binary) + pdf2image
    (requires Poppler). If these two are not installed on the system, it
    raises an explicit FileIngestionError (it does not silently return
    empty text).
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError as exc:
        raise FileIngestionError(
            "The 'pytesseract'/'pdf2image' packages required for the OCR fallback are not installed "
            "(it also requires Tesseract OCR + Poppler at system level)."
        ) from exc

    try:
        images = convert_from_path(pdf_path)
    except Exception as exc:
        raise FileIngestionError(
            f"'{pdf_path}': the PDF could not be converted to images (is Poppler installed?): {exc}"
        ) from exc

    try:
        return "\n".join(pytesseract.image_to_string(img) for img in images)
    except Exception as exc:
        raise FileIngestionError(f"'{pdf_path}': OCR failed (is Tesseract installed?): {exc}") from exc


def ingest_pdf(pdf_path: str, use_native_multimodal_for_scanned: bool = True) -> IngestedDocument:
    """
    Processes a single PDF: detects whether it has a text layer, chooses
    an extraction method accordingly ("text_layer" | "native_multimodal" |
    "ocr"), and fills in the file metadata (page count, estimated date).

    use_native_multimodal_for_scanned=True (default): if a scanned PDF is
    detected, the raw PDF bytes are kept (llm_extraction.py gives them to
    Gemini as multimodal input) -- local OCR is not run. If False is
    passed (when there is no Gemini access) the local OCR fallback kicks
    in.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileIngestionError(f"'{pdf_path}' was not found.")
    if path.suffix.lower() != ".pdf":
        raise FileIngestionError(f"'{pdf_path}': unsupported file format (only PDF is supported).")
    if path.stat().st_size == 0:
        raise FileIngestionError(f"'{pdf_path}': the file is empty.")

    text, page_count = extract_text_layer(pdf_path)
    warnings: list[str] = []

    if not is_scanned(text, page_count):
        return IngestedDocument(
            filename=path.name,
            page_count=page_count,
            extraction_method="text_layer",
            text=text,
            raw_bytes=None,
            detected_date=extract_first_date(text),
            warnings=warnings,
        )

    warnings.append(
        f"An average of {len(text) / max(page_count, 1):.0f} characters per page -- "
        "probably a scanned PDF; the text layer is insufficient."
    )

    if use_native_multimodal_for_scanned:
        raw_bytes = path.read_bytes()
        return IngestedDocument(
            filename=path.name,
            page_count=page_count,
            extraction_method="native_multimodal",
            text=None,
            raw_bytes=raw_bytes,
            detected_date=extract_first_date(text),  # best-effort from the weak text layer
            warnings=warnings,
        )

    ocr_text = ocr_extract_text(pdf_path)
    return IngestedDocument(
        filename=path.name,
        page_count=page_count,
        extraction_method="ocr",
        text=ocr_text,
        raw_bytes=None,
        detected_date=extract_first_date(ocr_text),
        warnings=warnings,
    )


def ingest_files(pdf_paths: list[str], use_native_multimodal_for_scanned: bool = True) -> list[IngestedDocument]:
    """
    Supports multi-file upload -- each file is processed separately
    (merging is the job of temporal_merge.py, not this module). If a file
    fails, a FileIngestionError stating which file failed is raised --
    the other files are not silently skipped.
    """
    if not pdf_paths:
        raise FileIngestionError("At least one PDF file must be provided.")
    return [ingest_pdf(p, use_native_multimodal_for_scanned) for p in pdf_paths]

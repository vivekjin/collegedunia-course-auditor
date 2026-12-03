"""Official PDF brochure and fee-structure extractor built on PyMuPDF."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from typing import Callable, Literal

import pymupdf

from src.utils.logger import get_logger

logger = get_logger(__name__)

PdfExtractionStatus = Literal[
    "extracted",
    "ocr_required",
    "partial_ocr_required",
    "invalid_or_corrupt_pdf",
    "encrypted_pdf",
]
PageExtractionSource = Literal["text_layer", "ocr", "ocr_unavailable", "ocr_unreliable"]
PdfOcrStatus = Literal["not_needed", "ocr_completed", "ocr_unavailable", "ocr_low_confidence"]
OcrPageRunner = Callable[[bytes, int], tuple[str, float | None]]

_MIN_MEANINGFUL_CHARS_PER_PAGE = 35
_MIN_RELIABLE_OCR_CONFIDENCE = 60.0
_HIGH_CONFIDENCE_OCR_THRESHOLD = 85.0


@dataclass(frozen=True)
class PdfPageContent:
    """Text, tables, and scan diagnostics for a single PDF page (1-indexed)."""

    page_number: int
    text: str
    tables: tuple[tuple[tuple[str, ...], ...], ...]
    char_count: int
    image_count: int
    likely_scanned: bool
    extraction_source: PageExtractionSource = "text_layer"
    ocr_confidence: float | None = None
    needs_manual_review: bool = False


@dataclass(frozen=True)
class PdfExtractionResult:
    """Structured extraction result for an official college PDF document."""

    source_url: str
    retrieved_at: str
    title: str | None
    page_count: int
    status: PdfExtractionStatus
    is_scanned_ocr_required: bool
    pages: tuple[PdfPageContent, ...] = field(default_factory=tuple)
    error_message: str | None = None
    ocr_status: PdfOcrStatus = "not_needed"

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def total_tables(self) -> int:
        return sum(len(p.tables) for p in self.pages)


def default_tesseract_ocr_runner() -> OcrPageRunner | None:
    """Return a local Tesseract OCR runner when both binary and Python bindings exist, else None."""
    if shutil.which("tesseract") is None:
        return None
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        return None

    def _run(png_bytes: bytes, _page_num: int) -> tuple[str, float | None]:
        img = Image.open(io.BytesIO(png_bytes))
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        words = [str(w).strip() for w in data.get("text", []) if str(w).strip()]
        confs: list[float] = []
        for raw_c in data.get("conf", []):
            try:
                val = float(raw_c)
            except (TypeError, ValueError):
                continue
            if val >= 0:
                confs.append(val)
        mean_conf = round(sum(confs) / len(confs), 2) if confs else None
        text = pytesseract.image_to_string(img) or " ".join(words)
        return text.strip(), mean_conf

    return _run


def _clean_cell(val: object) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def extract_pdf_bytes(
    pdf_bytes: bytes,
    *,
    source_url: str,
    retrieved_at: str,
    max_pages: int = 40,
    ocr_runner: OcrPageRunner | None = None,
    enable_ocr: bool = False,
) -> PdfExtractionResult:
    """Extract text, tables, and page numbers from PDF bytes, safely handling scanned pages."""
    if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF-"):
        return PdfExtractionResult(
            source_url=source_url,
            retrieved_at=retrieved_at,
            title=None,
            page_count=0,
            status="invalid_or_corrupt_pdf",
            is_scanned_ocr_required=False,
            error_message="Downloaded bytes do not start with a valid %PDF- header.",
        )

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return PdfExtractionResult(
            source_url=source_url,
            retrieved_at=retrieved_at,
            title=None,
            page_count=0,
            status="invalid_or_corrupt_pdf",
            is_scanned_ocr_required=False,
            error_message=f"PyMuPDF failed to open PDF: {type(exc).__name__}: {exc}",
        )

    try:
        if doc.is_encrypted:
            return PdfExtractionResult(
                source_url=source_url,
                retrieved_at=retrieved_at,
                title=None,
                page_count=len(doc),
                status="encrypted_pdf",
                is_scanned_ocr_required=False,
                error_message="PDF is password-encrypted and cannot be extracted automatically.",
            )

        total_pages = len(doc)
        if total_pages == 0:
            return PdfExtractionResult(
                source_url=source_url,
                retrieved_at=retrieved_at,
                title=None,
                page_count=0,
                status="invalid_or_corrupt_pdf",
                is_scanned_ocr_required=False,
                error_message="PDF contains zero pages.",
            )

        raw_title = (doc.metadata or {}).get("title") if doc.metadata else None
        pdf_title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None

        active_ocr_runner = ocr_runner if ocr_runner is not None else (default_tesseract_ocr_runner() if enable_ocr else None)
        extracted_pages: list[PdfPageContent] = []
        pages_to_read = min(total_pages, max_pages)
        ocr_succeeded_pages = 0
        ocr_failed_or_low_pages = 0
        ocr_unavailable_pages = 0

        for idx in range(pages_to_read):
            page = doc[idx]
            page_num = idx + 1
            text = (page.get_text("text") or "").strip()
            non_ws_len = len(re.sub(r"\s+", "", text))
            image_count = len(page.get_images(full=False))

            tables_list: list[tuple[tuple[str, ...], ...]] = []
            try:
                finder = page.find_tables()
                for tbl in getattr(finder, "tables", []):
                    raw_rows = tbl.extract() or []
                    cleaned_rows = tuple(
                        tuple(_clean_cell(cell) for cell in row)
                        for row in raw_rows
                        if row and any(_clean_cell(c) for c in row)
                    )
                    if cleaned_rows:
                        tables_list.append(cleaned_rows)
            except Exception as exc:
                logger.debug("Table detection skipped on %s page %d: %s", source_url, page_num, exc)

            likely_scanned = non_ws_len < _MIN_MEANINGFUL_CHARS_PER_PAGE and image_count > 0
            ext_source: PageExtractionSource = "text_layer"
            ocr_conf: float | None = None
            page_needs_review = False

            if likely_scanned:
                if active_ocr_runner is None:
                    ext_source = "ocr_unavailable"
                    page_needs_review = True
                    ocr_unavailable_pages += 1
                else:
                    try:
                        png_bytes = page.get_pixmap(dpi=200).tobytes("png")
                        ocr_text, ocr_conf = active_ocr_runner(png_bytes, page_num)
                        ocr_clean = (ocr_text or "").strip()
                        ocr_non_ws = len(re.sub(r"\s+", "", ocr_clean))
                    except Exception as exc:
                        logger.warning("OCR failed on %s page %d: %s", source_url, page_num, exc)
                        ocr_clean, ocr_non_ws, ocr_conf = "", 0, 0.0

                    conf_ok = ocr_conf is None or ocr_conf >= _MIN_RELIABLE_OCR_CONFIDENCE
                    if ocr_non_ws >= _MIN_MEANINGFUL_CHARS_PER_PAGE and conf_ok:
                        text = ocr_clean
                        non_ws_len = ocr_non_ws
                        ext_source = "ocr"
                        page_needs_review = ocr_conf is None or ocr_conf < _HIGH_CONFIDENCE_OCR_THRESHOLD
                        ocr_succeeded_pages += 1
                    else:
                        ext_source = "ocr_unreliable"
                        page_needs_review = True
                        ocr_failed_or_low_pages += 1

            extracted_pages.append(
                PdfPageContent(
                    page_number=page_num,
                    text=text,
                    tables=tuple(tables_list),
                    char_count=non_ws_len,
                    image_count=image_count,
                    likely_scanned=likely_scanned,
                    extraction_source=ext_source,
                    ocr_confidence=ocr_conf,
                    needs_manual_review=page_needs_review,
                )
            )

        unrecovered_scanned = ocr_unavailable_pages + ocr_failed_or_low_pages
        scanned_pages = sum(1 for p in extracted_pages if p.likely_scanned)
        empty_text_pages = sum(1 for p in extracted_pages if p.char_count < _MIN_MEANINGFUL_CHARS_PER_PAGE)

        if scanned_pages > 0 and unrecovered_scanned == 0 and ocr_succeeded_pages > 0:
            status: PdfExtractionStatus = "extracted"
            ocr_flag = False
            ocr_state: PdfOcrStatus = "ocr_completed"
            err = None
        elif unrecovered_scanned == len(extracted_pages) or (
            sum(p.char_count for p in extracted_pages) < _MIN_MEANINGFUL_CHARS_PER_PAGE
            and any(p.image_count > 0 for p in extracted_pages)
        ):
            status = "ocr_required"
            ocr_flag = True
            ocr_state = "ocr_low_confidence" if ocr_failed_or_low_pages > 0 else "ocr_unavailable"
            err = (
                "Scanned/image-only PDF OCR confidence too low or failed; routed to Manual_Review."
                if ocr_failed_or_low_pages > 0
                else "Scanned/image-only PDF detected (no selectable text layer); OCR is required."
            )
        elif unrecovered_scanned > 0 or empty_text_pages > (len(extracted_pages) / 2):
            status = "partial_ocr_required"
            ocr_flag = True
            ocr_state = "ocr_low_confidence" if ocr_failed_or_low_pages > 0 else "ocr_unavailable"
            err = (
                f"{unrecovered_scanned} of {len(extracted_pages)} page(s) require OCR or manual verification."
            )
        else:
            status = "extracted"
            ocr_flag = False
            ocr_state = "not_needed"
            err = None

        return PdfExtractionResult(
            source_url=source_url,
            retrieved_at=retrieved_at,
            title=pdf_title,
            page_count=total_pages,
            status=status,
            is_scanned_ocr_required=ocr_flag,
            pages=tuple(extracted_pages),
            error_message=err,
            ocr_status=ocr_state,
        )
    finally:
        doc.close()

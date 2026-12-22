from dataclasses import dataclass
from typing import Literal
import fitz  # PyMuPDF
import numpy as np
from app.config import get_settings
from app.models import OcrWord
from app.ocr_engine import ocr_engine
from app.preprocess import load_image_bgr_with_exif, preprocess_for_ocr


@dataclass
class LoadedPageWords:
    page_number: int
    source_mode: Literal["DIGITAL_PDF", "OCR"]
    rotation_applied: int
    words: list[OcrWord]


def _extract_digital_pdf_words(page: fitz.Page) -> list[OcrWord]:
    raw_words = page.get_text("words") or []
    words: list[OcrWord] = []
    for item in raw_words:
        if len(item) < 5:
            continue
        x1, y1, x2, y2, text = float(item[0]), float(item[1]), float(item[2]), float(item[3]), str(item[4]).strip()
        if not text:
            continue
        words.append(OcrWord(text=text, confidence=1.0, x1=x1, y1=y1, x2=x2, y2=y2))
    return words


def _render_pdf_page_bgr(page: fitz.Page, dpi: int) -> np.ndarray:
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    # PyMuPDF outputs RGB; convert to BGR for OpenCV/PaddleOCR
    if pix.n == 3:
        return arr[:, :, ::-1].copy()
    return arr.copy()


def extract_document_pages(file_bytes: bytes, content_type: str, filename: str) -> list[LoadedPageWords]:
    """
    Accept a PDF (digital, scanned, or multi-bill) or single image.
    Uses instant digital text extraction when a real PDF text layer exists,
    otherwise preprocesses and runs auto-oriented PaddleOCR.
    """
    settings = get_settings()
    is_pdf = (
        content_type == "application/pdf"
        or filename.lower().endswith(".pdf")
        or file_bytes[:4] == b"%PDF"
    )

    if not is_pdf:
        image_bgr = load_image_bgr_with_exif(file_bytes)
        prepared = preprocess_for_ocr(image_bgr)
        words, rotation = ocr_engine.auto_orient_and_ocr(prepared)
        return [
            LoadedPageWords(
                page_number=1,
                source_mode="OCR",
                rotation_applied=rotation,
                words=words,
            )
        ]

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        if doc.page_count > settings.max_pages:
            raise ValueError(
                f"PDF has {doc.page_count} pages, exceeding max allowed limit of {settings.max_pages}."
            )

        results: list[LoadedPageWords] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            digital_words = _extract_digital_pdf_words(page)
            # Scanned PDFs wrapped in PDF often contain only page numbers (e.g. "1", "2")
            if len(digital_words) >= 20:
                results.append(
                    LoadedPageWords(
                        page_number=idx + 1,
                        source_mode="DIGITAL_PDF",
                        rotation_applied=0,
                        words=digital_words,
                    )
                )
                continue

            bgr = _render_pdf_page_bgr(page, settings.pdf_render_dpi)
            prepared = preprocess_for_ocr(bgr)
            words, rotation = ocr_engine.auto_orient_and_ocr(prepared)
            results.append(
                LoadedPageWords(
                    page_number=idx + 1,
                    source_mode="OCR",
                    rotation_applied=rotation,
                    words=words,
                )
            )
        return results
    finally:
        doc.close()

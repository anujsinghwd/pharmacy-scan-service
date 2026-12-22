import threading
from typing import Any
import numpy as np
from app.config import get_settings
from app.models import OcrWord
from app.preprocess import rotate_bgr


_HEADER_HINTS = (
    "invoice",
    "tax",
    "batch",
    "mrp",
    "rate",
    "qty",
    "hsn",
    "gst",
    "exp",
    "amount",
    "item",
    "product",
)


def _orientation_quality_score(words: list[OcrWord]) -> tuple[float, bool]:
    """
    Score an OCR pass for upright orientation:
    - Penalizes boxes that are mostly vertical (sideways rotated pages).
    - Rewards recognized Indian invoice keywords and high confidence.
    Returns (score, looks_sideways).
    """
    if not words:
        return (0.0, False)

    horizontal_count = 0
    vertical_count = 0
    conf_sum = 0.0
    keyword_hits = 0

    for w in words:
        conf_sum += w.confidence
        if w.width >= w.height * 0.9:
            horizontal_count += 1
        elif w.height > w.width * 1.6:
            vertical_count += 1
        low = w.text.lower()
        for hint in _HEADER_HINTS:
            if hint in low:
                keyword_hits += 1
                break

    looks_sideways = vertical_count > horizontal_count
    avg_conf = conf_sum / max(1, len(words))
    # Strongly reward upright horizontal text + invoice keywords
    orientation_ratio = horizontal_count / max(1, horizontal_count + vertical_count)
    score = (orientation_ratio * 100.0) + (keyword_hits * 12.0) + (avg_conf * 30.0) + min(len(words), 150) * 0.1
    return (score, looks_sideways)


def _has_upright_header_above_footer(words: list[OcrWord]) -> bool:
    """Detect upside-down (180 deg) invoices by checking if 'invoice'/'gstin' appear below 'total'/'net amount'."""
    if not words:
        return True
    header_ys = [
        w.cy
        for w in words
        if any(k in w.text.lower() for k in ("tax invoice", "invoice no", "gstin", "item name", "batch"))
    ]
    footer_ys = [
        w.cy
        for w in words
        if any(k in w.text.lower() for k in ("net amount", "authorised signatory", "round", "total tax"))
    ]
    if not header_ys or not footer_ys:
        return True
    return (sum(header_ys) / len(header_ys)) <= (sum(footer_ys) / len(footer_ys))


class PaddleOcrEngine:
    """Thread-safe lazy singleton wrapper around PaddleOCR (CPU or GPU)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ocr: Any = None
        self._init_error: str | None = None

    def is_initialized(self) -> bool:
        return self._ocr is not None

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def _get_engine(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        with self._lock:
            if self._ocr is not None:
                return self._ocr
            try:
                from paddleocr import PaddleOCR  # type: ignore[import-untyped]

                settings = get_settings()
                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=settings.ocr_lang,
                    use_gpu=settings.ocr_use_gpu,
                    show_log=False,
                )
                self._init_error = None
                return self._ocr
            except Exception as exc:  # pragma: no cover - runtime dependency check
                self._init_error = str(exc)
                raise

    def run_raw_ocr(self, image_bgr: np.ndarray) -> list[OcrWord]:
        engine = self._get_engine()
        with self._lock:
            result = engine.ocr(image_bgr, cls=True)

        words: list[OcrWord] = []
        if not result:
            return words

        lines = result[0] if isinstance(result, list) and len(result) > 0 else []
        if not lines:
            return words

        for entry in lines:
            if not entry or len(entry) < 2:
                continue
            box, text_info = entry[0], entry[1]
            if not text_info or len(text_info) < 2:
                continue
            text = str(text_info[0]).strip()
            if not text:
                continue
            confidence = float(text_info[1])
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            words.append(
                OcrWord(
                    text=text,
                    confidence=round(confidence, 4),
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                )
            )
        return words

    def auto_orient_and_ocr(self, image_bgr: np.ndarray) -> tuple[list[OcrWord], int]:
        """
        Run OCR and auto-fix rotated phone photos (0, 90, 180, 270 deg).
        Fast path runs only once on already-upright pages.
        """
        words_0 = self.run_raw_ocr(image_bgr)
        score_0, sideways_0 = _orientation_quality_score(words_0)

        best_words = words_0
        best_score = score_0
        best_rotation = 0

        if sideways_0 or len(words_0) < 8:
            for deg in (90, 270):
                rotated = rotate_bgr(image_bgr, deg)
                words_r = self.run_raw_ocr(rotated)
                score_r, _ = _orientation_quality_score(words_r)
                if score_r > best_score:
                    best_words = words_r
                    best_score = score_r
                    best_rotation = deg

        if best_words and not _has_upright_header_above_footer(best_words):
            flip_deg = (best_rotation + 180) % 360
            rotated_flip = rotate_bgr(image_bgr, flip_deg)
            words_f = self.run_raw_ocr(rotated_flip)
            score_f, _ = _orientation_quality_score(words_f)
            if _has_upright_header_above_footer(words_f) and score_f >= best_score * 0.85:
                best_words = words_f
                best_rotation = flip_deg

        return best_words, best_rotation


ocr_engine = PaddleOcrEngine()

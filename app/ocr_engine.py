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
    orientation_ratio = horizontal_count / max(1, horizontal_count + vertical_count)
    score = (
        (orientation_ratio * 100.0)
        + (keyword_hits * 12.0)
        + (avg_conf * 30.0)
        + min(len(words), 150) * 0.1
    )
    return (score, looks_sideways)


def _has_upright_header_above_footer(words: list[OcrWord]) -> bool:
    """Detect upside-down (180 deg) invoices by comparing header vs footer vertical positions."""
    if not words:
        return True
    header_ys = [
        w.cy
        for w in words
        if any(k in w.text.lower() for k in ("tax invoice", "invoice n", "gstin", "item name", "batch"))
    ]
    footer_ys = [
        w.cy
        for w in words
        if any(k in w.text.lower() for k in ("net amount", "authorised signatory", "round", "total tax"))
    ]
    if not header_ys or not footer_ys:
        return True
    return (sum(header_ys) / len(header_ys)) <= (sum(footer_ys) / len(footer_ys))


def _box_to_word(box: Any, text: Any, confidence: Any) -> OcrWord | None:
    cleaned = str(text).strip()
    if not cleaned:
        return None
    xs = [float(pt[0]) for pt in box]
    ys = [float(pt[1]) for pt in box]
    return OcrWord(
        text=cleaned,
        confidence=round(float(confidence), 4),
        x1=min(xs),
        y1=min(ys),
        x2=max(xs),
        y2=max(ys),
    )


class OcrEngine:
    """
    Thread-safe lazy singleton OCR engine.
    - Default: 'rapidocr' (PaddleOCR PP-OCRv4 models on ONNX Runtime — fast & deadlock-free on macOS ARM64 & Linux CPU).
    - Optional: 'paddleocr' (native PaddlePaddle runtime, selectable via OCR_ENGINE=paddleocr).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Any = None
        self._backend: str | None = None
        self._init_error: str | None = None

    def is_initialized(self) -> bool:
        return self._engine is not None

    @property
    def backend_name(self) -> str:
        return self._backend or get_settings().ocr_engine.strip().lower()

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def _get_engine(self) -> tuple[str, Any]:
        if self._engine is not None and self._backend is not None:
            return self._backend, self._engine
        with self._lock:
            if self._engine is not None and self._backend is not None:
                return self._backend, self._engine
            settings = get_settings()
            requested = settings.ocr_engine.strip().lower()
            try:
                if requested == "paddleocr":
                    from paddleocr import PaddleOCR  # type: ignore[import-untyped]

                    self._engine = PaddleOCR(
                        use_angle_cls=True,
                        lang=settings.ocr_lang,
                        use_gpu=settings.ocr_use_gpu,
                        show_log=False,
                    )
                    self._backend = "paddleocr"
                else:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

                    self._engine = RapidOCR()
                    self._backend = "rapidocr"
                self._init_error = None
                return self._backend, self._engine
            except Exception as exc:  # pragma: no cover - runtime dependency check
                self._init_error = str(exc)
                raise

    def run_raw_ocr(self, image_bgr: np.ndarray) -> list[OcrWord]:
        backend, engine = self._get_engine()
        words: list[OcrWord] = []

        if backend == "paddleocr":
            with self._lock:
                result = engine.ocr(image_bgr, cls=True)
            lines = result[0] if isinstance(result, list) and len(result) > 0 else []
            for entry in lines or []:
                if not entry or len(entry) < 2 or not entry[1] or len(entry[1]) < 2:
                    continue
                word = _box_to_word(entry[0], entry[1][0], entry[1][1])
                if word:
                    words.append(word)
            return words

        with self._lock:
            result, _elapse = engine(image_bgr)
        for entry in result or []:
            if not entry or len(entry) < 3:
                continue
            word = _box_to_word(entry[0], entry[1], entry[2])
            if word:
                words.append(word)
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


ocr_engine = OcrEngine()

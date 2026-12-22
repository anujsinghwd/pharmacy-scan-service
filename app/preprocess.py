from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image_bgr_with_exif(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR array respecting EXIF orientation."""
    with Image.open(BytesIO(image_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resize_for_ocr(image: np.ndarray, min_side: int = 1200, max_side: int = 2400) -> np.ndarray:
    """Keep document images in a sharp, CPU-friendly resolution window for PaddleOCR."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if longest < min_side:
        scale = min_side / float(longest)
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return image


def rotate_bgr(image: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate image clockwise by 0, 90, 180, or 270 degrees."""
    deg = degrees_cw % 360
    if deg == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def try_perspective_flatten(image: np.ndarray) -> np.ndarray:
    """
    Attempt to locate a white invoice sheet against a darker background (e.g., table/bedsheet)
    and apply a 4-point perspective warp. Falls back safely to the original image.
    """
    h, w = image.shape[:2]
    img_area = float(h * w)
    if img_area <= 0:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    best_quad: np.ndarray | None = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.25 * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best_quad = approx.reshape(4, 2).astype("float32")
            break

    if best_quad is None:
        return image

    rect = _order_quad_points(best_quad)
    tl, tr, br, bl = rect
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_width = int(max(width_a, width_b))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_height = int(max(height_a, height_b))

    if max_width < 300 or max_height < 300:
        return image

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def enhance_document_contrast(image: np.ndarray) -> np.ndarray:
    """Gentle CLAHE illumination normalization for uneven phone-camera lighting."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    merged = cv2.merge((l_norm, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Full preprocessing chain used before running OCR."""
    flattened = try_perspective_flatten(image)
    resized = resize_for_ocr(flattened)
    return enhance_document_contrast(resized)

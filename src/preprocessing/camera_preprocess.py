"""
camera_preprocess.py

Prepares phone/camera captures so they resemble the whiteboard-style inputs
the segmentation + CNN pipeline expects (white background, centered ink, 800x400).
"""

from __future__ import annotations

import cv2
import numpy as np

# Must match CANVAS_WIDTH / CANVAS_HEIGHT in UI/src/constants/canvas.js
TARGET_W = 800
TARGET_H = 400
MAX_LONG_EDGE = 1600
MIN_LONG_EDGE = 800


def prepare_camera_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize a camera photo: denoise, boost contrast, deskew, crop to content,
    and letterbox onto a white canvas matching the UI draw board (800x400).
    """
    if image is None or image.size == 0:
        raise ValueError("Empty camera image.")

    bgr = _ensure_bgr(image)
    bgr = _resize_by_long_edge(bgr, MAX_LONG_EDGE)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    gray = _sharpen(gray)  # compensate for blurry camera optics

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = _normalize_illumination(gray)

    # Deskew before cropping so the crop is axis-aligned
    bgr = _deskew(bgr, gray)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = _normalize_illumination(gray)

    cropped = _auto_crop_content(bgr, gray)
    cropped = _resize_by_long_edge(cropped, MIN_LONG_EDGE, upscale_small=True)

    return _letterbox_white_canvas(cropped, TARGET_W, TARGET_H)


def build_camera_debug_stages(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return BGR/grayscale stages for UI debug (no encoding)."""
    bgr = _ensure_bgr(image)
    raw = bgr.copy()
    scaled = _resize_by_long_edge(bgr.copy(), MAX_LONG_EDGE)

    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    sharpened = _sharpen(denoised)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(sharpened)
    normalized = _normalize_illumination(enhanced)

    deskewed = _deskew(scaled, normalized)
    deskewed_gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    deskewed_gray = _normalize_illumination(deskewed_gray)

    cropped = _auto_crop_content(deskewed, deskewed_gray)
    prepared = _letterbox_white_canvas(
        _resize_by_long_edge(cropped, MIN_LONG_EDGE, upscale_small=True),
        TARGET_W,
        TARGET_H,
    )

    from src.preprocessing.preprocess import preprocess
    from src.segmentation.segment import segment
    from src.segmentation.order import merge_overlapping_boxes, order_symbols

    binary = preprocess(prepared)
    raw_boxes = segment(binary)
    merged = merge_overlapping_boxes(raw_boxes)
    ordered = order_symbols(merged)

    overlay = prepared.copy()
    for box in ordered:
        x, y, w, h = box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 200, 0), 2)

    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    return {
        "raw": raw,
        "enhanced": cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR),
        "prepared": prepared,
        "preprocessed": binary_bgr,
        "boxes_overlay": overlay,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _resize_by_long_edge(
    image: np.ndarray,
    target_long: int,
    *,
    upscale_small: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if not upscale_small and long_edge <= target_long:
        return image
    if upscale_small and long_edge >= target_long:
        return image
    scale = target_long / long_edge
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten shadows using a large-scale background estimate."""
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=25, sigmaY=25)
    norm = cv2.divide(gray, bg, scale=128)
    return np.clip(norm, 0, 255).astype(np.uint8)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    """
    Unsharp mask: sharpens blurry camera photos by subtracting a blurred
    version from the original. This is the standard technique used in
    photo editing software to recover edge definition.
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(gray, 1.8, blurred, -0.8, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _deskew(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect the dominant text/stroke angle via Hough lines and rotate the image
    to be axis-aligned. Skips correction if no reliable angle is found or if
    the detected skew is negligible (< 0.5 degrees).
    """
    # Threshold to get ink pixels for line detection
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=60)
    if lines is None:
        return bgr

    angles = []
    for line in lines:
        rho, theta = line[0]
        # Convert to degrees relative to horizontal; keep only near-horizontal lines
        angle_deg = np.degrees(theta) - 90
        if abs(angle_deg) < 20:  # Only correct small skews, ignore near-vertical lines
            angles.append(angle_deg)

    if not angles:
        return bgr

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:  # Skew too small to bother correcting
        return bgr

    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        bgr, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def _auto_crop_content(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Crop to the ink region with padding.

    Uses a multi-strategy approach:
    1. Try Otsu threshold on blurred illumination-normalized image
    2. If Otsu mask is too sparse/dense, fall back to adaptive threshold
    3. Validate that the crop is meaningfully smaller than the full image
       (if crop > 80% of the image, Otsu probably caught noise, not ink)
    4. If all strategies fail, return the full image — better to pass the
       whole frame through than to silently crop to nothing.
    """
    H, W = bgr.shape[:2]
    full_area = H * W

    def _try_crop(mask: np.ndarray):
        """Try to get a valid crop rect from a binary mask."""
        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        coords = cv2.findNonZero(opened)
        if coords is None:
            return None
        x, y, w, h = cv2.boundingRect(coords)
        # Reject crop if it covers more than 80% of the image area
        # (means the mask caught the background, not the ink)
        if (w * h) > full_area * 0.80:
            return None
        # Reject crop if it's suspiciously tiny (less than 2% of image)
        if (w * h) < full_area * 0.02:
            return None
        pad_x = int(w * 0.10) + 15
        pad_y = int(h * 0.10) + 15
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x)
        y2 = min(H, y + h + pad_y)
        return bgr[y1:y2, x1:x2]

    # Strategy 1: Otsu on Gaussian-blurred illumination-normalized image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    crop = _try_crop(mask_otsu)
    if crop is not None:
        return crop

    # Strategy 2: Adaptive threshold (more robust on uneven/low-contrast images)
    mask_adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    crop = _try_crop(mask_adaptive)
    if crop is not None:
        return crop

    # Strategy 3: Fixed threshold at 180 (catches dark ink on light paper)
    _, mask_fixed = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    crop = _try_crop(mask_fixed)
    if crop is not None:
        return crop

    # All strategies failed — return full image
    return bgr



def _letterbox_white_canvas(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center content on a white canvas (draw-board dimensions)."""
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h) * 0.92
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    return canvas

"""Build optional debug images for the UI (no matplotlib window)."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing.camera_preprocess import build_camera_debug_stages
from src.preprocessing.preprocess import preprocess
from src.segmentation.order import merge_overlapping_boxes, order_symbols
from src.segmentation.segment import segment
from src.ui.image_utils import encode_image_bgr


def _encode_stage(images: dict[str, np.ndarray]) -> dict[str, str]:
    return {key: encode_image_bgr(img) for key, img in images.items()}


def build_debug_images(image: np.ndarray, source: str = "upload") -> dict[str, str]:
    """
    Return base64-encoded PNGs for pipeline debug panels.
    Camera source includes extra preprocessing stages.
    """
    if source == "camera":
        stages = build_camera_debug_stages(image)
        return _encode_stage(stages)

    working = image.copy()
    original = working.copy()
    binary = preprocess(working)
    raw_boxes = segment(binary)
    merged = merge_overlapping_boxes(raw_boxes)
    ordered = order_symbols(merged)

    overlay = original.copy()
    for box in ordered:
        x, y, w, h = box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    out = {
        "preprocessed": encode_image_bgr(binary_bgr),
        "boxes_overlay": encode_image_bgr(overlay),
    }
    if source != "draw":
        out["prepared"] = encode_image_bgr(working)
    return out


def build_camera_preview(image_b64_payload: str) -> dict:
    """Debug-only camera preprocessing preview (no full pipeline)."""
    from src.ui.image_utils import decode_image_payload

    image = decode_image_payload(image_b64_payload)
    stages = build_camera_debug_stages(image)
    encoded = _encode_stage(stages)
    return {"status": "success", "debug": encoded}

"""Decode UI image payloads (base64 / data URLs) into OpenCV BGR arrays."""

from __future__ import annotations

import base64

import cv2
import numpy as np


def decode_image_payload(payload: str) -> np.ndarray:
    """Decode a base64 string or data URL into a BGR image."""
    if not payload:
        raise ValueError("Empty image payload.")

    data = payload.strip()
    if "," in data:
        data = data.split(",", 1)[1]

    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes.")
    return image


def encode_image_bgr(image: np.ndarray, ext: str = ".png") -> str:
    """Encode a BGR or grayscale image as a base64 PNG/JPEG string (no data-URL prefix)."""
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError("Could not encode image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")

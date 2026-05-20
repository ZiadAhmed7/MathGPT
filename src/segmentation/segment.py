"""
segment.py

Extracts individual symbol bounding boxes from preprocessed binary silhouettes.

Steps:
1. Contour Detection: Finds disconnected white pixel groupings.
2. Filtering: Discards tiny point noise.
3. EMNIST-style Formatting: Centers, pads to square, and resizes to 28x28.

Input : Binary image (uint8, 0 or 255), white symbols on black background.
Output: Lists of [x, y, w, h] boxes, and formatted 28x28 patch images.
"""

import cv2
import numpy as np
from typing import List

# Minimum area as a fraction of the total image area.
# This makes the filter adaptive to any image resolution or camera distance.
_AREA_FRACTION = 0.00007  # ~0.007% of image area — lenient enough for blurry cameras
_ABS_MIN_AREA = 12         # Hard floor for very small images
MIN_W = 2
MIN_H = 2


def segment(binary_image: np.ndarray) -> List[List[int]]:
    """
    Finds and returns bounding boxes [x, y, w, h] of all symbols in the image.
    The minimum area filter scales with the image resolution so it suppresses
    paper-grain noise from camera captures without discarding real symbols.
    """
    img_area = binary_image.shape[0] * binary_image.shape[1]
    min_area = max(_ABS_MIN_AREA, int(img_area * _AREA_FRACTION))

    # cv2.RETR_EXTERNAL: Only detects the outermost contour boundary.
    # cv2.CHAIN_APPROX_SIMPLE: Compresses redundant points to save RAM.
    contours, _ = cv2.findContours(
        binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w < MIN_W or h < MIN_H:
            continue

        boxes.append([x, y, w, h])

    return boxes


def to_28x28(crop: np.ndarray) -> np.ndarray:
    """
    Pads, centers, and resizes a cropped symbol to 28x28 grayscale, 
    matching EMNIST's exact visual footprint to optimize CNN classification.
    """
    h, w = crop.shape[:2]
    max_dim = max(h, w)

    # --- 1. SQUARE STANDARDIZATION ---
    # Resizing a wide/short symbol (like '=') directly to a square causes extreme distortion.
    # Instead, we construct a black square canvas first, then draw the crop perfectly centered on it.
    canvas = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y_offset = (max_dim - h) // 2
    x_offset = (max_dim - w) // 2
    canvas[y_offset : y_offset + h, x_offset : x_offset + w] = crop

    # --- 2. EMNIST MARGIN PADDING ---
    # EMNIST/MNIST digits do not touch the extreme edges of the 28x28 frame.
    # We add a 15% boundary margin to prevent the CNN from experiencing boundary distortion.
    pad = max(int(max_dim * 0.15), 2)
    padded_size = max_dim + 2 * pad
    padded = np.zeros((padded_size, padded_size), dtype=np.uint8)
    padded[pad : pad + max_dim, pad : pad + max_dim] = canvas

    # --- 3. SIZE STANDARDIZATION ---
    # Resize to standard 28x28. INTER_AREA is ideal for shrinking pixel clusters cleanly.
    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)

    return resized


def extract_patch(binary_image: np.ndarray, box: List[int]) -> np.ndarray:
    """
    Crops the bounded region from the source binary image and formats it to 28x28.
    """
    x, y, w, h = box
    crop = binary_image[y : y + h, x : x + w]
    return to_28x28(crop)

"""
preprocess.py

Cleans and binarizes raw input images (mobile photos, whiteboard, scanned papers) 
prior to symbol segmentation.

Steps:
1. Grayscale Conversion: Standardizes color format to 1-channel.
2. First Median Blur: Filters out salt-and-pepper noise while preserving edges.
3. Gaussian Adaptive Thresholding: Automatically binarizes images locally, 
   rendering the system highly resilient to shadows and lighting gradients.
4. Second Median Blur: Removes localized salt-and-pepper noise artifacts from adaptive thresholding.
5. Morphological Dilation & Erosion (Closing): Fills micro-holes in hand-drawn lines 
   and smooths outer contour paths.

Input : BGR or grayscale NumPy array (OpenCV image)
Output: Binary NumPy array (uint8, 0 or 255), white symbols on black background
"""

import cv2
import numpy as np


def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Cleans and binarizes an input image so that mathematical symbols appear
    as white (255) pixels on a black (0) background, optimized for contour extraction.
    """
    # --- 1. COLOR STANDARDIZATION ---
    # Convert BGR camera/UI images to single-channel grayscale if necessary.
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # --- 2. PRE-THRESHOLD NOISE FILTERING ---
    # We apply a 3x3 Median Blur rather than Gaussian Blur because Median Blurring
    # is exceptional at eliminating point noise (spikes) while keeping edges razor sharp.
    blurred = cv2.medianBlur(gray, 3)

    # --- 3. GAUSSIAN ADAPTIVE THRESHOLDING (UNEVEN ILLUMINATION ROBUSTNESS) ---
    # Rather than using global thresholding (like Otsu's), which fails if there are shadows 
    # or gradients on white paper, Gaussian Adaptive Thresholding computes optimal local 
    # thresholds for every pixel dynamically based on its 11x11 pixel neighborhood.
    #
    # We check average image brightness (mean_val) to handle both:
    # - Light Backgrounds (whiteboard/paper): we invert (BINARY_INV) so writing becomes white.
    # - Dark Backgrounds (dark mode/chalkboard): we keep standard binarization (BINARY).
    mean_val = np.mean(gray)
    if mean_val > 127:
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
    else:
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

    # --- 4. POST-THRESHOLD NOISE CLEANUP ---
    # Local thresholding occasionally creates tiny scattered dark/light speckles.
    # A second quick median blur eliminates these thresholding artifacts cleanly.
    cleaned_thresh = cv2.medianBlur(thresh, 3)

    # --- 5. MORPHOLOGICAL STRUCTURE ENHANCEMENT ---
    # Dilation thickens hand-drawn lines to bridge tiny gap trembles in ink.
    # Erosion then restores the original stroke size, leaving clean, continuous lines.
    # This combination operates like a highly stable Morphological Close.
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(cleaned_thresh, kernel, iterations=1)
    eroded = cv2.erode(dilated, kernel, iterations=1)

    return eroded

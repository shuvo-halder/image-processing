"""Edge detection, thresholding and contour analysis."""

import cv2
import numpy as np

from .basics import to_bgr, to_gray

THRESHOLD_METHODS = ("adaptive", "binary", "otsu")


def _odd(value):
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def canny(image, low=100, high=200):
    """Canny edge detector (returns a 2D 0/255 image)."""
    return cv2.Canny(to_gray(image), int(low), int(high))


def sobel(image, ksize=3):
    """Sobel gradient magnitude, normalized back to 0-255."""
    gray = to_gray(image)
    size = _odd(ksize)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=size)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=size)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def laplacian(image, ksize=3):
    """Laplacian edge map (absolute values, scaled to 0-255)."""
    gray = to_gray(image)
    result = cv2.Laplacian(gray, cv2.CV_64F, ksize=_odd(ksize))
    return cv2.convertScaleAbs(result)


def threshold(image, method="otsu", value=127, block=11, c_value=2.0):
    """Binarize an image.

    method: ``binary`` (fixed ``value``), ``otsu`` (automatic value) or
    ``adaptive`` (local mean, good for uneven lighting).
    """
    gray = to_gray(image)

    if method == "binary":
        _, output = cv2.threshold(gray, int(value), 255, cv2.THRESH_BINARY)
    elif method == "otsu":
        _, output = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        output = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            _odd(block),
            float(c_value),
        )
    else:
        raise ValueError(f"unknown threshold method {method!r} (use {THRESHOLD_METHODS})")

    return output


def detect_contours(image, min_area=0.0):
    """Find external contours, dropping any smaller than ``min_area`` pixels."""
    binary = image if image.ndim == 2 else threshold(image, "otsu")

    found = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # OpenCV 3 returns (image, contours, hierarchy); OpenCV 4 returns (contours, hierarchy).
    contours = found[-2]
    return [c for c in contours if cv2.contourArea(c) >= float(min_area)]


def draw_contours(image, contours, color=(0, 255, 0), thickness=2):
    """Draw contours on top of the original image."""
    canvas = to_bgr(image).copy()
    cv2.drawContours(canvas, contours, -1, color, int(thickness))
    return canvas


def contour_areas(contours):
    """Contour areas, largest first."""
    return sorted((cv2.contourArea(c) for c in contours), reverse=True)

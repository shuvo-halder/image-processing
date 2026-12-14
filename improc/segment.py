"""Segmentation: k-means colour quantization, GrabCut and watershed."""

import cv2
import numpy as np

from .basics import to_bgr


def parse_rect(text):
    """Parse ``"x,y,w,h"`` into a tuple of four ints."""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError(f"rect must be 'x,y,w,h', got {text!r}")
    try:
        return tuple(int(float(part)) for part in parts)
    except ValueError:
        raise ValueError(f"invalid rect {text!r} (expected x,y,w,h)") from None


def kmeans_quantize(image, colors=5, attempts=3):
    """Reduce the image to ``colors`` dominant colours with k-means."""
    colors = int(colors)
    if not 2 <= colors <= 32:
        raise ValueError("colors must be between 2 and 32")

    channel_count = 1 if image.ndim == 2 else image.shape[2]
    data = image.reshape((-1, channel_count)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        data,
        colors,
        None,
        criteria,
        max(1, int(attempts)),
        cv2.KMEANS_PP_CENTERS,
    )
    centers = np.clip(centers, 0, 255).astype(np.uint8)
    quantized = centers[labels.flatten()]
    return quantized.reshape(image.shape)


def grabcut(image, rect=None, iterations=1):
    """Extract the foreground inside ``rect`` (default: 10% margin).

    Background pixels are set to black.
    """
    base = to_bgr(image)
    height, width = base.shape[:2]

    if rect is None:
        margin_x = max(1, int(width * 0.1))
        margin_y = max(1, int(height * 0.1))
        box = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)
    elif isinstance(rect, str):
        box = parse_rect(rect)
    else:
        box = tuple(int(v) for v in rect)

    x, y, w, h = box
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"rect {box} does not fit inside the image ({width}x{height})")

    mask = np.zeros((height, width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(
        base,
        mask,
        box,
        background,
        foreground,
        max(1, int(iterations)),
        cv2.GC_INIT_WITH_RECT,
    )
    keep = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(
        np.uint8
    )
    return base * keep[:, :, None]


def watershed(image, marker_threshold=0.5):
    """Automatic marker watershed; useful for touching objects on plain backgrounds.

    Returns the image with watershed boundaries drawn in red.
    """
    base = to_bgr(image)
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), dtype=np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_background = cv2.dilate(opening, kernel, iterations=3)

    distance = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if float(distance.max()) <= 0:
        return base

    ratio = float(np.clip(marker_threshold, 0.1, 0.9))
    _, sure_foreground = cv2.threshold(distance, ratio * distance.max(), 255, 0)
    sure_foreground = sure_foreground.astype(np.uint8)
    unknown = cv2.subtract(sure_background, sure_foreground)

    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(base, markers)

    canvas = base.copy()
    canvas[markers == -1] = (0, 0, 255)
    return canvas

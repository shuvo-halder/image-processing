"""Morphological operations (dilate, erode, open, close)."""

import cv2

MORPH_OPS = ("dilate", "erode", "open", "close")


def _kernel(size):
    size = max(1, int(size))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def dilate(image, kernel=3, iterations=1):
    """Grow white regions — closes small holes in edges/masks."""
    return cv2.dilate(image, _kernel(kernel), iterations=max(1, int(iterations)))


def erode(image, kernel=3, iterations=1):
    """Shrink white regions — removes small noise specks."""
    return cv2.erode(image, _kernel(kernel), iterations=max(1, int(iterations)))


def morph_open(image, kernel=3, iterations=1):
    """Erosion then dilation: remove small noise, keep big shapes."""
    return cv2.morphologyEx(
        image, cv2.MORPH_OPEN, _kernel(kernel), iterations=max(1, int(iterations))
    )


def morph_close(image, kernel=3, iterations=1):
    """Dilation then erosion: fill small gaps and holes."""
    return cv2.morphologyEx(
        image, cv2.MORPH_CLOSE, _kernel(kernel), iterations=max(1, int(iterations))
    )


def morphology(image, op="dilate", kernel=3, iterations=1):
    """Dispatch to one of :data:`MORPH_OPS`."""
    handlers = {
        "dilate": dilate,
        "erode": erode,
        "open": morph_open,
        "close": morph_close,
    }
    try:
        handler = handlers[op]
    except KeyError:
        raise ValueError(f"unknown morphology op {op!r} (use {MORPH_OPS})") from None
    return handler(image, kernel, iterations)

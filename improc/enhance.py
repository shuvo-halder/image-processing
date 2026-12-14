"""Contrast and brightness enhancement."""

import cv2

from .basics import to_bgr, to_gray


def equalize_hist(image):
    """Global histogram equalization.

    For colour images only the luminance channel is equalized, so the
    colours stay natural.
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image)

    lab = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.equalizeHist(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def clahe(image, clip=2.0, tile=8):
    """Contrast Limited Adaptive Histogram Equalization (better than global)."""
    tile = max(1, int(tile))
    equalizer = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tile, tile))

    if image.ndim == 2:
        return equalizer.apply(image)

    lab = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = equalizer.apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def adjust_brightness_contrast(image, brightness=0, contrast=1.0):
    """``out = contrast * image + brightness`` (values saturate at 0-255)."""
    return cv2.convertScaleAbs(image, alpha=float(contrast), beta=float(brightness))


def auto_contrast(image):
    """Stretch the luminance range so the darkest pixel is 0 and brightest 255."""
    if image.ndim == 2:
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

    lab = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.normalize(lightness, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def grayscale_equalized(image):
    """Convenience helper: grayscale + equalization."""
    return cv2.equalizeHist(to_gray(image))

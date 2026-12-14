"""Smoothing, denoising and sharpening filters."""

import cv2
import numpy as np


def _odd(value):
    """OpenCV kernels must be odd-sized."""
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def gaussian_blur(image, ksize=5, sigma=0.0):
    """Gaussian blur — the usual first step before edge detection."""
    size = _odd(ksize)
    return cv2.GaussianBlur(image, (size, size), sigma)


def median_blur(image, ksize=5):
    """Median blur — removes salt-and-pepper noise, keeps edges."""
    return cv2.medianBlur(image, _odd(ksize))


def bilateral(image, diameter=9, sigma_color=75, sigma_space=75):
    """Edge-preserving smoothing."""
    return cv2.bilateralFilter(image, int(diameter), sigma_color, sigma_space)


def denoise(image, strength=10):
    """Non-local means denoising (grayscale or colour)."""
    strength = max(1, int(strength))
    if image.ndim == 2:
        return cv2.fastNlMeansDenoising(
            image, None, h=strength, templateWindowSize=7, searchWindowSize=21
        )
    return cv2.fastNlMeansDenoisingColored(
        image, None, strength, strength, 7, 21
    )


def sharpen(image, amount=1.0, radius=3):
    """Unsharp mask: ``image + amount * (image - blurred)``."""
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def unsharp_mask(image, amount=1.0, radius=3):
    """Alias kept for readability."""
    return sharpen(image, amount, radius)

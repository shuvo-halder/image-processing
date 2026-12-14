"""Frequency-domain filtering with the 2D FFT."""

import numpy as np

from .basics import to_gray

FFT_KINDS = ("highpass", "lowpass")


def fft_filter(image, kind="lowpass", radius=30):
    """Low-pass (smooth) or high-pass (edges) filter in the frequency domain."""
    if kind not in FFT_KINDS:
        raise ValueError(f"invalid fft filter {kind!r} (use {FFT_KINDS})")

    gray = to_gray(image).astype(np.float32)
    height, width = gray.shape

    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    center_y, center_x = height // 2, width // 2
    y, x = np.ogrid[:height, :width]
    distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

    radius = max(1.0, float(radius))
    mask = distance <= radius
    if kind == "highpass":
        mask = ~mask

    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * mask))
    return np.clip(np.abs(restored), 0, 255).astype(np.uint8)

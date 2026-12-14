"""Synthetic noise, useful for testing denoising filters."""

import numpy as np

NOISE_KINDS = ("gaussian", "salt_pepper", "speckle")


def add_noise(image, kind="gaussian", level=25.0, seed=0):
    """Add synthetic noise to an image.

    * ``gaussian``   — additive noise with standard deviation ``level``
    * ``salt_pepper`` — ``level`` percent of pixels turned to 0 or 255
    * ``speckle``    — multiplicative noise, ``level`` / 100 as std-dev
    """
    if kind not in NOISE_KINDS:
        raise ValueError(f"unknown noise kind {kind!r} (use {NOISE_KINDS})")

    rng = np.random.default_rng(int(seed))
    level = float(level)

    if kind == "gaussian":
        noise = rng.normal(0.0, level, size=image.shape)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    if kind == "salt_pepper":
        proportion = float(np.clip(level / 100.0, 0.0, 1.0))
        output = image.copy()
        height, width = image.shape[:2]
        selected = rng.random((height, width)) < proportion
        black = rng.random((height, width)) < 0.5
        output[selected & black] = 0
        output[selected & ~black] = 255
        return output

    noise = rng.normal(1.0, max(level, 0.0) / 100.0, size=image.shape)
    noisy = image.astype(np.float32) * noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

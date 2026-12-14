"""Display helpers shared by the CLI and the Colab notebook."""

import cv2
import numpy as np

from .basics import to_bgr


def to_rgb(image):
    """Convert BGR/BGRA/grayscale to RGB for matplotlib."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _pad_to(image, height, width, value=255):
    top = (height - image.shape[0]) // 2
    bottom = height - image.shape[0] - top
    left = (width - image.shape[1]) // 2
    right = width - image.shape[1] - left
    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value
    )


def side_by_side(before, after, labels=("Before", "After"), gap=12, bar=34, bg=255):
    """Build one image with ``before`` and ``after`` next to each other.

    Images of different sizes are padded (centred) to the same canvas, so
    this also works after a resize.
    """
    left = to_bgr(before)
    right = to_bgr(after)

    height = max(left.shape[0], right.shape[0])
    width = max(left.shape[1], right.shape[1])
    left = _pad_to(left, height, width, bg)
    right = _pad_to(right, height, width, bg)

    divider = np.full((height, gap, 3), bg, dtype=np.uint8)
    canvas = np.hstack([left, divider, right])

    strip = np.full((bar, canvas.shape[1], 3), bg, dtype=np.uint8)
    for text, x in zip(labels, (0, width + gap)):
        cv2.putText(
            strip,
            str(text),
            (x + 10, bar - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return np.vstack([strip, canvas])

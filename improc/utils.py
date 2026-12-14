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


def compose_row(images, labels=None, gap=12, bar=34, bg=255):
    """Lay images out in one horizontal row, optionally with a label bar.

    Images of different sizes are padded (centred) to the same cell size, so
    this also works after a resize or channel split.
    """
    if not images:
        raise ValueError("compose_row needs at least one image")

    tiles = [to_bgr(image) for image in images]
    height = max(tile.shape[0] for tile in tiles)
    width = max(tile.shape[1] for tile in tiles)
    tiles = [_pad_to(tile, height, width, bg) for tile in tiles]

    divider = np.full((height, gap, 3), bg, dtype=np.uint8)
    parts = []
    for index, tile in enumerate(tiles):
        if index:
            parts.append(divider)
        parts.append(tile)
    canvas = np.hstack(parts)

    if labels:
        strip = np.full((bar, canvas.shape[1], 3), bg, dtype=np.uint8)
        x = 0
        for index, label in enumerate(labels):
            if index:
                x += gap
            cv2.putText(
                strip,
                str(label),
                (x + 10, bar - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            x += width
        canvas = np.vstack([strip, canvas])
    return canvas


def side_by_side(before, after, labels=("Before", "After"), gap=12, bar=34, bg=255):
    """Build one image with ``before`` and ``after`` next to each other."""
    return compose_row([before, after], labels=labels, gap=gap, bar=bar, bg=bg)


"""Geometric transforms: crop, rotate, flip, pad and perspective warp."""

import cv2
import numpy as np

PAD_MODES = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
}

FLIP_DIRECTIONS = {"horizontal": 1, "vertical": 0, "both": -1}


def _fill_value(image, value):
    """OpenCV needs a multi-value tuple for colour images, a scalar for gray."""
    if image.ndim == 3 and np.isscalar(value):
        return (int(value),) * 4
    return value


def crop(image, x=0, y=0, width=None, height=None):
    """Cut out the rectangle ``(x, y, width, height)``."""
    if width is None or height is None:
        raise ValueError("crop needs both width and height")
    img_h, img_w = image.shape[:2]
    x, y = int(x), int(y)
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("crop width and height must be positive")
    if x < 0 or y < 0:
        raise ValueError("crop x and y must be zero or positive")

    x2 = min(img_w, x + width)
    y2 = min(img_h, y + height)
    if x >= x2 or y >= y2:
        raise ValueError("crop region is outside the image")
    return image[y:y2, x:x2].copy()


def rotate(image, angle, expand=False, border_value=0):
    """Rotate counter-clockwise by ``angle`` degrees."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)

    if expand:
        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])
        new_width = int(round(height * sin + width * cos))
        new_height = int(round(height * cos + width * sin))
        matrix[0, 2] += new_width / 2.0 - center[0]
        matrix[1, 2] += new_height / 2.0 - center[1]
    else:
        new_width, new_height = width, height

    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        borderValue=_fill_value(image, border_value),
    )


def flip(image, direction="horizontal"):
    """Flip horizontally, vertically or both."""
    if direction not in FLIP_DIRECTIONS:
        raise ValueError(
            f"invalid flip direction {direction!r} (use {tuple(FLIP_DIRECTIONS)})"
        )
    return cv2.flip(image, FLIP_DIRECTIONS[direction])


def pad(image, left=0, top=0, right=0, bottom=0, border_value=255, mode="constant"):
    """Add a border around the image."""
    left, top, right, bottom = (max(0, int(v)) for v in (left, top, right, bottom))
    if left == top == right == bottom == 0:
        raise ValueError("pad needs at least one positive side (left/top/right/bottom)")
    if mode not in PAD_MODES:
        raise ValueError(f"invalid pad mode {mode!r} (use {tuple(PAD_MODES)})")
    return cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        PAD_MODES[mode],
        value=_fill_value(image, border_value),
    )


def order_points(points):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    total = pts.sum(axis=1)
    diff = pts[:, 1] - pts[:, 0]

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(total)]  # top-left
    ordered[2] = pts[np.argmax(total)]  # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def parse_points(text):
    """Parse ``"x1,y1,x2,y2,x3,y3,x4,y4"`` into a 4x2 float array."""
    try:
        values = [
            float(part)
            for part in str(text).replace(";", ",").split(",")
            if part.strip() != ""
        ]
    except ValueError:
        raise ValueError(
            f"invalid points {text!r} (expected x1,y1,x2,y2,x3,y3,x4,y4)"
        ) from None
    if len(values) != 8:
        raise ValueError(
            f"points needs 8 numbers (4 corners), got {len(values)}: {text!r}"
        )
    return np.array(values, dtype=np.float32).reshape(4, 2)


def warp_perspective(image, points, width=None, height=None, border_value=0):
    """Flatten a quadrilateral (4 corners) into a rectangle."""
    source = order_points(parse_points(points) if isinstance(points, str) else points)
    top_left, top_right, bottom_right, bottom_left = source

    if width is None:
        width = max(
            np.linalg.norm(bottom_right - bottom_left),
            np.linalg.norm(top_right - top_left),
        )
    if height is None:
        height = max(
            np.linalg.norm(top_right - bottom_right),
            np.linalg.norm(top_left - bottom_left),
        )
    width, height = int(round(width)), int(round(height))
    if width <= 0 or height <= 0:
        raise ValueError("invalid output size for perspective warp")

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        borderValue=_fill_value(image, border_value),
    )

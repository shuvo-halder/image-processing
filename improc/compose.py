"""Blending, bitwise operations and text overlays / watermarks."""

import cv2
import numpy as np

from .basics import to_bgr

NAMED_COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "orange": (0, 165, 255),
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
}

BITWISE_OPS = {
    "and": cv2.bitwise_and,
    "or": cv2.bitwise_or,
    "xor": cv2.bitwise_xor,
}

POSITIONS = (
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "center",
    "top",
    "bottom",
)


def parse_color(value):
    """Accept ``"r,g,b"`` (0-255) or a colour name and return a BGR tuple."""
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return tuple(int(v) for v in value)

    text = str(value).strip().lower()
    if text in NAMED_COLORS:
        return NAMED_COLORS[text]

    parts = [part.strip() for part in text.split(",")]
    if len(parts) == 3:
        try:
            red, green, blue = (
                max(0, min(255, int(float(part)))) for part in parts
            )
            return (blue, green, red)
        except ValueError:
            pass

    raise ValueError(
        f"invalid colour {value!r} (use 'r,g,b' or one of {sorted(NAMED_COLORS)})"
    )


def _match_size(image, height, width):
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


def blend(image, other, alpha=0.5):
    """Blend ``image`` with ``other``: ``alpha=0`` gives only ``image``."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    base = to_bgr(image)
    layer = _match_size(to_bgr(other), base.shape[0], base.shape[1])
    return cv2.addWeighted(base, 1.0 - alpha, layer, alpha, 0)


def bitwise(image, other, op="and"):
    """Bitwise AND / OR / XOR between two images (resized to match)."""
    if op not in BITWISE_OPS:
        raise ValueError(f"invalid bitwise op {op!r} (use {tuple(BITWISE_OPS)})")
    base = to_bgr(image)
    layer = _match_size(to_bgr(other), base.shape[0], base.shape[1])
    return BITWISE_OPS[op](base, layer)


def text_size(text, font_scale, thickness):
    """Pixel width, height and baseline of a text string."""
    (width, height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    return width, height, baseline


def _text_origin(position, width, height, text_width, text_height, margin):
    if position in ("top-left", "top-right", "top"):
        y = margin + text_height
    elif position in ("bottom-left", "bottom-right", "bottom"):
        y = height - margin - 4
    else:  # center
        y = (height + text_height) // 2

    if position in ("top-left", "bottom-left"):
        x = margin
    elif position in ("top-right", "bottom-right"):
        x = width - text_width - margin
    else:
        x = (width - text_width) // 2
    return x, y


def draw_text(
    image,
    text,
    origin,
    font_scale=0.7,
    color=(255, 255, 255),
    thickness=2,
    outline=True,
):
    """Draw one line of text with an optional black outline."""
    canvas = to_bgr(image).copy()
    x, y = int(origin[0]), int(origin[1])
    if outline:
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 3,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def wrap_text(text, max_width, font_scale, thickness):
    """Split text into lines that fit inside ``max_width`` pixels."""
    words = str(text).split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width, _, _ = text_size(candidate, font_scale, thickness)
        if width <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def watermark(
    image,
    text,
    position="bottom-right",
    text_scale=0.7,
    opacity=0.5,
    color="255,255,255",
):
    """Draw a semi-transparent text watermark on the image."""
    if position not in POSITIONS:
        raise ValueError(f"invalid position {position!r} (use {POSITIONS})")
    base = to_bgr(image)
    height, width = base.shape[:2]
    text_width, text_height, _ = text_size(text, text_scale, 2)
    x, y = _text_origin(position, width, height, text_width, text_height, 12)

    overlay = base.copy()
    cv2.putText(
        overlay,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        text_scale,
        parse_color(color),
        2,
        cv2.LINE_AA,
    )
    opacity = float(np.clip(opacity, 0.0, 1.0))
    return cv2.addWeighted(overlay, opacity, base, 1.0 - opacity, 0)

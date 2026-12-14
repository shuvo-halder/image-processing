"""Colour-space helpers, range masking, channel split and histograms."""

import cv2
import numpy as np

from .basics import to_bgr, to_gray

COLORSPACES = ("hsv", "bgr")


def to_hsv(image):
    """BGR/gray image -> HSV (H in 0-179, S and V in 0-255)."""
    return cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2HSV)


def to_lab(image):
    """BGR/gray image -> CIELAB."""
    return cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2LAB)


def parse_range(text, name="range"):
    """Parse ``"h,s,v"`` into a tuple of three ints."""
    try:
        values = [int(round(float(part))) for part in str(text).split(",") if part.strip()]
    except ValueError:
        raise ValueError(
            f"invalid {name} {text!r} (expected three numbers like 0,100,100)"
        ) from None
    if len(values) != 3:
        raise ValueError(f"{name} needs 3 comma-separated numbers, got {text!r}")
    return tuple(values)


def in_range(image, lower, upper, colorspace="hsv"):
    """Binary mask of pixels whose colour falls between ``lower`` and ``upper``.

    For HSV remember OpenCV's ranges: H 0-179, S 0-255, V 0-255.
    """
    if colorspace not in COLORSPACES:
        raise ValueError(f"invalid colorspace {colorspace!r} (use {COLORSPACES})")
    low = parse_range(lower, "lower") if isinstance(lower, str) else tuple(lower)
    high = parse_range(upper, "upper") if isinstance(upper, str) else tuple(upper)
    if any(not (0 <= value <= 255) for value in (*low, *high)):
        raise ValueError("range values must be between 0 and 255")

    space = to_hsv(image) if colorspace == "hsv" else to_bgr(image)
    low_array = np.array(low, dtype=np.uint8)
    high_array = np.array(high, dtype=np.uint8)
    return cv2.inRange(space, low_array, high_array)


def channel_names(image):
    if image.ndim == 2:
        return ("Gray",)
    if image.shape[2] == 4:
        return ("Blue", "Green", "Red", "Alpha")
    return ("Blue", "Green", "Red")


def split_channels(image):
    """Return a list of single-channel (2D) images."""
    if image.ndim == 2:
        return [image.copy()]
    return [image[:, :, index] for index in range(image.shape[2])]


def select_channel(image, channel=0):
    """Return one channel as a 2D image."""
    channels = split_channels(image)
    channel = int(channel)
    if not 0 <= channel < len(channels):
        raise ValueError(
            f"channel must be between 0 and {len(channels) - 1} for this image"
        )
    return channels[channel]


def histogram_plot(image, mode="rgb"):
    """Render an intensity histogram with matplotlib and return it as a BGR image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if mode not in ("rgb", "gray"):
        raise ValueError(f"invalid histogram mode {mode!r} (use 'rgb' or 'gray')")

    figure = Figure(figsize=(8, 5), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)

    if image.ndim == 2 or mode == "gray":
        gray = to_gray(image)
        axes.hist(gray.ravel(), bins=256, range=(0, 256), color="black", histtype="step")
        axes.set_title("Grayscale intensity histogram")
    else:
        bgr = to_bgr(image)
        for label, index, color in (
            ("Blue", 0, "blue"),
            ("Green", 1, "green"),
            ("Red", 2, "red"),
        ):
            axes.hist(
                bgr[:, :, index].ravel(),
                bins=256,
                range=(0, 256),
                color=color,
                alpha=0.4,
                label=label,
            )
        axes.legend()
        axes.set_title("RGB channel histograms")

    axes.set_xlabel("Pixel intensity")
    axes.set_ylabel("Pixel count")
    axes.set_xlim(0, 255)
    figure.tight_layout()
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR).copy()

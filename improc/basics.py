"""Basic image information and geometry helpers."""

import cv2


def to_gray(image):
    """Return a 2D grayscale copy of ``image`` (works for gray/BGR/BGRA)."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_bgr(image):
    """Return a 3-channel BGR copy of ``image`` (works for gray/BGR/BGRA)."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def info(image):
    """Describe an image: resolution, channels, dtype and bit depth."""
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    return {
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}",
        "channels": channels,
        "dtype": str(image.dtype),
        "bit_depth": image.dtype.itemsize * 8,
        "megapixels": round(width * height / 1e6, 2),
    }


def resize(image, width=None, height=None, scale=None, keep_aspect=True):
    """Resize an image.

    Give either ``scale`` (e.g. 0.5) or ``width``/``height``. With only one
    side given, the other side is derived. With both sides given and
    ``keep_aspect`` the image is fitted inside that box.
    """
    if scale is None and width is None and height is None:
        raise ValueError("resize needs width, height or scale")

    height_in, width_in = image.shape[:2]

    if scale is not None:
        new_width = max(1, round(width_in * scale))
        new_height = max(1, round(height_in * scale))
    else:
        if width is None:
            width = round(width_in * height / height_in)
        if height is None:
            height = round(height_in * width / width_in)
        if keep_aspect:
            ratio = min(width / width_in, height / height_in)
            new_width = max(1, round(width_in * ratio))
            new_height = max(1, round(height_in * ratio))
        else:
            new_width, new_height = width, height

    shrinking = new_width * new_height < width_in * height_in
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)

"""Loading and saving images.

Files are read/written as raw bytes instead of using ``cv2.imread`` /
``cv2.imwrite`` directly, because those fail on non-ASCII paths on Windows.
"""

import os
from urllib.request import Request, urlopen

import cv2
import numpy as np


class ImageLoadError(Exception):
    """Raised when an image cannot be read, decoded, downloaded or written."""


def _decode(data):
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageLoadError("could not decode image data (unsupported or corrupted file)")
    return image


def load_image(source):
    """Load an image from a file path, an http(s) URL, raw bytes or an array.

    The image keeps its native format: BGR for colour, BGRA when it has an
    alpha channel, 2D for grayscale.
    """
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (bytes, bytearray)):
        return _decode(bytes(source))
    if not isinstance(source, str):
        raise TypeError(f"unsupported image source: {type(source)!r}")

    if source.lower().startswith(("http://", "https://")):
        request = Request(source, headers={"User-Agent": "improc/0.1"})
        try:
            with urlopen(request, timeout=30) as response:
                return _decode(response.read())
        except Exception as exc:
            raise ImageLoadError(f"could not download {source}: {exc}") from exc

    if not os.path.isfile(source):
        raise ImageLoadError(f"file not found: {source}")

    with open(source, "rb") as handle:
        return _decode(handle.read())


def save_image(path, image, quality=None):
    """Write ``image`` to ``path`` and return the path that was written.

    ``quality`` (1-100) is used for JPEG and WebP output and ignored for
    lossless formats.
    """
    root, extension = os.path.splitext(path)
    if not extension:
        extension = ".png"
        path = root + extension

    params = []
    lowered = extension.lower()
    if quality is not None and lowered in (".jpg", ".jpeg", ".webp"):
        quality = max(1, min(100, int(quality)))
        code = (
            cv2.IMWRITE_JPEG_QUALITY
            if lowered in (".jpg", ".jpeg")
            else cv2.IMWRITE_WEBP_QUALITY
        )
        params = [int(code), quality]

    ok, buffer = cv2.imencode(extension, image, params)
    if not ok:
        raise ImageLoadError(f"could not encode image as {extension!r}")

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(buffer.tobytes())
    return path

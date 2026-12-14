"""Image quality metrics, statistics, EXIF metadata and compression tests."""

import os

import cv2
import numpy as np

from .basics import to_bgr, to_gray


def _same_shape(a, b):
    if a.ndim != b.ndim or a.shape[:2] != b.shape[:2]:
        raise ValueError(f"images must have the same shape, got {a.shape} and {b.shape}")
    if a.ndim == 3 and a.shape[2] != b.shape[2]:
        raise ValueError(f"images must have the same channels, got {a.shape} and {b.shape}")


def mse(a, b):
    """Mean squared error between two images."""
    _same_shape(a, b)
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(a, b):
    """Peak signal-to-noise ratio in dB (inf for identical images)."""
    error = mse(a, b)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / error))


def ssim(a, b):
    """Mean structural similarity (Wang et al.) on grayscale, 1.0 = identical."""
    first = to_gray(a).astype(np.float64)
    second = to_gray(b).astype(np.float64)
    if first.shape != second.shape:
        raise ValueError(f"images must have the same size, got {a.shape} and {b.shape}")

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(first, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(second, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(first * first, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(second * second, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(first * second, (11, 11), 1.5) - mu1_mu2

    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(min(1.0, np.mean(numerator / denominator)))


def image_stats(image):
    """Basic pixel statistics of an image (on luminance)."""
    gray = to_gray(image)
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "channels": 1 if image.ndim == 2 else image.shape[2],
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "median": float(np.median(gray)),
    }


def format_stats(data):
    return "\n".join(
        [
            f"size      : {data['width']} x {data['height']}",
            f"channels  : {data['channels']}",
            f"mean      : {data['mean']:.2f}",
            f"std       : {data['std']:.2f}",
            f"min / max : {data['min']} / {data['max']}",
            f"median    : {data['median']:.2f}",
        ]
    )


def contour_stats(image, min_area=0.0):
    """Geometry of each contour: area, bounding box and centroid."""
    from .edges import detect_contours

    rows = []
    for contour in detect_contours(image, min_area):
        x, y, w, h = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = x + w / 2.0, y + h / 2.0
        rows.append(
            {
                "area": float(cv2.contourArea(contour)),
                "bbox": (int(x), int(y), int(w), int(h)),
                "centroid": (float(cx), float(cy)),
            }
        )
    rows.sort(key=lambda row: row["area"], reverse=True)
    return rows


def exif_data(path):
    """Read EXIF tags with Pillow. Returns ``{}`` when the file has none."""
    try:
        from PIL import ExifTags, Image
    except ImportError as exc:
        raise ValueError("EXIF reading needs Pillow (pip install pillow)") from exc

    if not os.path.isfile(path):
        raise ValueError(f"EXIF needs a local file, got {path!r}")

    with Image.open(path) as image:
        raw = image.getexif()

    tags = {}
    for tag_id, value in raw.items():
        name = ExifTags.TAGS.get(tag_id, str(tag_id))
        tags[str(name)] = str(value)
    return tags


def format_exif(tags, max_extra=10):
    if not tags:
        return "no EXIF metadata found"
    preferred = (
        "Make",
        "Model",
        "DateTime",
        "ExposureTime",
        "FNumber",
        "ISOSpeedRatings",
        "FocalLength",
        "ImageWidth",
        "ImageLength",
        "Orientation",
    )
    lines = [f"{key}: {tags[key]}" for key in preferred if key in tags]
    extra = [(key, value) for key, value in tags.items() if key not in preferred]
    lines.extend(f"{key}: {value}" for key, value in extra[:max_extra])
    return "\n".join(lines)


def jpeg_encode(image, quality=75):
    """Encode an image as JPEG bytes at the given quality (1-100)."""
    quality = max(1, min(100, int(quality)))
    ok, buffer = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise ValueError("could not encode image as JPEG")
    return buffer.tobytes()


def _plain(image):
    """Gray stays gray, BGR stays BGR, BGRA becomes BGR (for JPEG round-trips)."""
    if image.ndim == 2:
        return image
    return to_bgr(image)


def compress(image, quality=75):
    """JPEG round-trip: returns ``(decoded_image, bytes, psnr_vs_original)``."""
    source = _plain(image)
    data = jpeg_encode(source, quality)
    flag = cv2.IMREAD_GRAYSCALE if source.ndim == 2 else cv2.IMREAD_COLOR
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    score = psnr(source, decoded) if decoded is not None else float("nan")
    return decoded, len(data), float(score)


def compression_chart(image, qualities=(20, 40, 60, 75, 90, 100)):
    """Plot JPEG file size and PSNR against quality; returns a BGR image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    source = _plain(image)
    rows = []
    for quality in qualities:
        data = jpeg_encode(source, quality)
        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        rows.append((quality, len(data) / 1024.0, psnr(source, decoded)))

    figure = Figure(figsize=(9, 4.5), dpi=100)
    FigureCanvasAgg(figure)

    axes = figure.add_subplot(121)
    axes.plot([row[0] for row in rows], [row[1] for row in rows], marker="o")
    axes.set_title("JPEG size vs quality")
    axes.set_xlabel("Quality")
    axes.set_ylabel("Size (KB)")
    axes.grid(alpha=0.3)

    axes = figure.add_subplot(122)
    axes.plot([row[0] for row in rows], [row[2] for row in rows], marker="o")
    axes.set_title("PSNR vs quality")
    axes.set_xlabel("Quality")
    axes.set_ylabel("PSNR (dB)")
    axes.grid(alpha=0.3)

    figure.tight_layout()
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR).copy()

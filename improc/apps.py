"""Mini projects built on top of the core operations.

Each app is a small end-to-end recipe exposed through ``--app`` in the CLI
(and usable directly from Python/Colab). The parameter descriptions use the
same :class:`improc.ops.Param` format as regular operations, so the CLI
auto-generates their flags from this registry.
"""

import os
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from . import analysis, basics, compose, edges, enhance, filters, ml, utils
from .ops import Param, resolve_params

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


@dataclass(frozen=True)
class App:
    """One mini project."""

    name: str
    help: str
    handler: Callable[[Any, dict], tuple]
    params: tuple = ()
    folder: bool = False


def parse_size(text):
    """Parse ``"413x531"`` into ``(413, 531)``."""
    parts = str(text).lower().replace(" ", "").split("x")
    if len(parts) != 2:
        raise ValueError(f"size must look like WIDTHxHEIGHT, got {text!r}")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"invalid size {text!r}") from None
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive, got {text!r}")
    return width, height


# --------------------------------------------------------------------------
# document scan
# --------------------------------------------------------------------------


def _scan(image, p):
    gray = basics.to_gray(image)
    denoised = filters.denoise(gray, p["denoise_strength"])
    boosted = enhance.clahe(denoised, clip=2.0, tile=8)
    if p["threshold_mode"] == "adaptive":
        result = edges.threshold(boosted, "adaptive", 127, 15, 10.0)
    else:
        result = edges.threshold(boosted, "otsu")
    return result, f"scan ready ({p['threshold_mode']}, denoise {p['denoise_strength']})"


# --------------------------------------------------------------------------
# passport / ID photo
# --------------------------------------------------------------------------


def _pad_crop(image, x0, y0, width, height, background):
    """Cut ``width x height`` starting at ``(x0, y0)``, padding outside."""
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    image_height, image_width = image.shape[:2]
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(image_width, x0 + width)
    src_y1 = min(image_height, y0 + height)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        canvas[
            dst_y0 : dst_y0 + (src_y1 - src_y0),
            dst_x0 : dst_x0 + (src_x1 - src_x0),
        ] = image[src_y0:src_y1, src_x0:src_x1]
    return canvas


def _passport(image, p):
    base = basics.to_bgr(image)
    height, width = base.shape[:2]
    target_width, target_height = parse_size(p["photo_size"])
    background = compose.parse_color(p["bg_color"])
    aspect = target_width / float(target_height)

    faces = ml.face_boxes(base)
    if faces:
        # largest face is the main subject
        fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        center_x = fx + fw / 2.0
        center_y = fy + fh * 0.55
        crop_height = fh * 2.6
        crop_width = crop_height * aspect
        if crop_width < fw * 1.6:
            crop_width = fw * 1.6
            crop_height = crop_width / aspect
        note = "face detected"
    else:
        center_x, center_y = width / 2.0, height / 2.0
        if width / float(height) > aspect:
            crop_height = float(height)
            crop_width = crop_height * aspect
        else:
            crop_width = float(width)
            crop_height = crop_width / aspect
        note = "no face found, centre crop used"

    crop_width = max(1, int(round(crop_width)))
    crop_height = max(1, int(round(crop_height)))
    x0 = int(round(center_x - crop_width / 2.0))
    y0 = int(round(center_y - crop_height / 2.0))
    cropped = _pad_crop(base, x0, y0, crop_width, crop_height, background)

    shrinking = crop_width > target_width or crop_height > target_height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    photo = cv2.resize(cropped, (target_width, target_height), interpolation=interpolation)

    if p["ai_bg"]:
        cutout, message = ml.remove_background(photo)
        if cutout.ndim == 3 and cutout.shape[2] == 4:
            alpha = cutout[:, :, 3:4].astype(np.float32) / 255.0
            fill = np.full((target_height, target_width, 3), background, np.float32)
            blended = cutout[:, :, :3].astype(np.float32) * alpha + fill * (1.0 - alpha)
            photo = np.clip(blended, 0, 255).astype(np.uint8)
            note += ", background replaced"
        else:
            note += ", rembg missing (GrabCut used, background kept)"
    return photo, f"passport photo {target_width}x{target_height} ({note})"


# --------------------------------------------------------------------------
# face blur
# --------------------------------------------------------------------------


def _face_blur(image, p):
    canvas = basics.to_bgr(image).copy()
    faces = ml.face_boxes(image)
    strength = max(1, int(p["blur_strength"]))
    height, width = canvas.shape[:2]

    for x, y, w, h in faces:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        region = canvas[y0:y1, x0:x1]
        if p["face_mode"] == "blur":
            kernel = strength | 1
            canvas[y0:y1, x0:x1] = cv2.GaussianBlur(region, (kernel, kernel), 0)
        elif p["face_mode"] == "pixelate":
            block = max(2, strength // 4)
            small_w = max(1, region.shape[1] // block)
            small_h = max(1, region.shape[0] // block)
            small = cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA)
            canvas[y0:y1, x0:x1] = cv2.resize(
                small, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        else:
            canvas[y0:y1, x0:x1] = 0
    return canvas, f"faces hidden: {len(faces)} ({p['face_mode']})"


# --------------------------------------------------------------------------
# meme generator
# --------------------------------------------------------------------------


def _meme_text(canvas, text, at_top, margin):
    text = text.strip()
    if not text:
        return
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.7, min(width, height) / 450.0 * 1.4)
    thickness = max(2, int(round(scale * 2)))
    outline = thickness + 3
    lines = compose.wrap_text(text, int(width * 0.92), scale, outline)

    line_height = int(28 * scale)
    block_height = line_height * len(lines)
    if at_top:
        y = margin + line_height
    else:
        y = height - margin - block_height + line_height

    for line in lines:
        (text_width, _), _ = cv2.getTextSize(line, font, scale, outline)
        x = max(2, (width - text_width) // 2)
        cv2.putText(canvas, line, (x, y), font, scale, (0, 0, 0), outline, cv2.LINE_AA)
        cv2.putText(canvas, line, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height


def _meme(image, p):
    canvas = basics.to_bgr(image).copy()
    top = str(p["top_text"] or "")
    bottom = str(p["bottom_text"] or "")
    if p["uppercase"]:
        top, bottom = top.upper(), bottom.upper()
    margin = max(8, int(canvas.shape[0] * 0.04))
    _meme_text(canvas, top, True, margin)
    _meme_text(canvas, bottom, False, margin)
    return canvas, "meme created"


# --------------------------------------------------------------------------
# photo gallery
# --------------------------------------------------------------------------


def _gallery(folder, p):
    if not os.path.isdir(folder):
        raise ValueError(f"not a directory: {folder}")
    names = sorted(
        name
        for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not names:
        raise ValueError(f"no images found in {folder}")

    from .io import ImageLoadError, load_image

    images = []
    labels = []
    skipped = 0
    for name in names[:60]:
        try:
            images.append(load_image(os.path.join(folder, name)))
            labels.append(name)
        except ImageLoadError:
            skipped += 1
    if not images:
        raise ValueError(f"no readable images found in {folder}")

    sheet = utils.contact_sheet(
        images, labels=labels, cols=p["cols"], cell=p["cell"]
    )
    summary = f"gallery: {len(images)} image(s)"
    if len(names) > 60:
        summary += f" (showing first 60 of {len(names)})"
    if skipped:
        summary += f", {skipped} unreadable"
    return sheet, summary


# --------------------------------------------------------------------------
# denoise benchmark
# --------------------------------------------------------------------------


def _denoise_bench(image, p):
    base = basics.to_bgr(image)
    strength = max(1, int(p["denoise_strength"]))
    candidates = [
        ("original", base),
        ("gaussian", filters.gaussian_blur(base, ksize=5)),
        ("median", filters.median_blur(base, ksize=5)),
        ("bilateral", filters.bilateral(base)),
        ("nlmeans", filters.denoise(base, strength)),
    ]
    labels = []
    results = []
    lines = []
    for name, output in candidates:
        if output.shape != base.shape:
            output = cv2.resize(output, (base.shape[1], base.shape[0]))
        score = analysis.psnr(base, output)
        text = f"{name}: {'inf' if score == float('inf') else f'{score:.2f}'} dB"
        labels.append(text)
        lines.append(f"  {name:<10} PSNR vs input: {'inf' if score == float('inf') else f'{score:.2f}'} dB")
        results.append(output)

    sheet = utils.contact_sheet(results, labels=labels, cols=len(results), cell=260)
    return sheet, "denoise benchmark\n" + "\n".join(lines)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


APPS = {
    app.name: app
    for app in (
        App(
            "scan",
            "turn a photo of a document into a clean scan",
            _scan,
            (
                Param(
                    "threshold_mode",
                    "choice",
                    "adaptive",
                    "binarization method",
                    ("adaptive", "otsu"),
                ),
                Param("denoise_strength", "int", 7, "denoise strength before thresholding"),
            ),
        ),
        App(
            "passport",
            "crop an ID / passport photo around the detected face",
            _passport,
            (
                Param("photo_size", "str", "413x531", "output size WIDTHxHEIGHT"),
                Param(
                    "bg_color",
                    "str",
                    "255,255,255",
                    "background colour (r,g,b or name)",
                ),
                Param("ai_bg", "bool", False, "replace background with rembg if installed"),
            ),
        ),
        App(
            "face-blur",
            "hide faces with blur, pixelation or black boxes",
            _face_blur,
            (
                Param("face_mode", "choice", "blur", "how to hide faces", ("blur", "pixelate", "box")),
                Param("blur_strength", "int", 35, "blur kernel / pixel block size"),
            ),
        ),
        App(
            "meme",
            "add top and bottom caption text to an image",
            _meme,
            (
                Param("top_text", "str", "", "caption on top"),
                Param("bottom_text", "str", "", "caption at the bottom"),
                Param("uppercase", "bool", True, "convert text to upper case"),
            ),
        ),
        App(
            "gallery",
            "build a labelled contact sheet from a folder of images",
            _gallery,
            (
                Param("cols", "int", 4, "number of columns"),
                Param("cell", "int", 240, "thumbnail size in pixels"),
            ),
            folder=True,
        ),
        App(
            "denoise-bench",
            "compare gaussian, median, bilateral and NL-means denoising",
            _denoise_bench,
            (
                Param("denoise_strength", "int", 10, "NL-means denoise strength"),
            ),
        ),
    )
}


def get_app(name):
    if name not in APPS:
        raise ValueError(f"unknown app {name!r} (run --apps to see the list)")
    return APPS[name]


def _resolved(app, explicit):
    allowed = {param.name for param in app.params}
    raw = {
        key: value
        for key, value in (explicit or {}).items()
        if key in allowed and value is not None
    }
    return resolve_params(app.params, raw)


def run_app(name, image, explicit=None):
    """Run an image app (everything except folder apps)."""
    app = get_app(name)
    if app.folder:
        raise ValueError(f"app {name!r} works on a folder, not a single image")
    return app.handler(image, _resolved(app, explicit))


def run_folder_app(name, folder, explicit=None):
    """Run a folder app (``gallery``) on a directory path."""
    app = get_app(name)
    if not app.folder:
        raise ValueError(f"app {name!r} works on a single image, not a folder")
    return app.handler(folder, _resolved(app, explicit))


def format_apps():
    width = max(len(name) for name in APPS) if APPS else 4
    lines = []
    for name in sorted(APPS):
        suffix = "  (folder)" if APPS[name].folder else ""
        lines.append(f"  {name:<{width}}  {APPS[name].help}{suffix}")
    return "\n".join(lines)

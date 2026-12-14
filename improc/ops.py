"""Central operation registry.

One place describes every operation, its parameters and how to run it.
The CLI (``improc/cli.py``), the Colab notebooks and the Gradio UI all read
from this registry, so a new operation is added once and appears everywhere.
"""

from dataclasses import dataclass
from typing import Any, Callable

from . import (
    analysis,
    basics,
    color,
    compose,
    edges,
    enhance,
    features,
    filters,
    freq,
    geometry,
    io,
    ml,
    morph,
    noise,
    segment,
    stitch,
    utils,
)

# Kinds of parameters the CLI/UI know how to build controls for.
KINDS = ("int", "float", "str", "bool", "choice")


@dataclass(frozen=True)
class Param:
    """Description of one operation parameter."""

    name: str
    kind: str = "float"
    default: Any = None
    help: str = ""
    choices: tuple = ()
    required: bool = False

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown parameter kind {self.kind!r} for {self.name}")


@dataclass(frozen=True)
class Op:
    """One image operation."""

    name: str
    help: str
    handler: Callable[[Any, dict], tuple]
    params: tuple = ()


def _format_info(data):
    return "\n".join(
        [
            f"resolution : {data['resolution']} ({data['megapixels']} MP)",
            f"channels   : {data['channels']}",
            f"dtype      : {data['dtype']}",
            f"bit depth  : {data['bit_depth']} bit/channel",
        ]
    )


def _resize(image, p):
    if p["width"] is None and p["height"] is None and p["scale"] is None:
        raise ValueError("resize needs --width, --height or --scale")
    result = basics.resize(
        image, p["width"], p["height"], p["scale"], keep_aspect=p["keep_aspect"]
    )
    summary = (
        f"resized {basics.info(image)['resolution']} -> "
        f"{basics.info(result)['resolution']}"
    )
    return result, summary


def _contours(image, p):
    found = edges.detect_contours(image, p["min_area"])
    annotated = edges.draw_contours(image, found)
    summary = f"contours found: {len(found)}"
    areas = edges.contour_areas(found)[:5]
    if areas:
        summary += " | largest areas: " + ", ".join(f"{area:.0f}" for area in areas)
    return annotated, summary


def _morph(image, p):
    result = morph.morphology(image, p["morph"], p["kernel"], p["iterations"])
    return result, f"morphology: {p['morph']}"


def _threshold(image, p):
    result = edges.threshold(image, p["method"], p["value"], p["block"], p["c_value"])
    return result, f"threshold method: {p['method']}"


def _crop(image, p):
    result = geometry.crop(image, p["x"], p["y"], p["width"], p["height"])
    return result, f"cropped to {basics.info(result)['resolution']}"


def _pad(image, p):
    result = geometry.pad(
        image,
        p["left"],
        p["top"],
        p["right"],
        p["bottom"],
        p["pad_value"],
        p["pad_mode"],
    )
    return result, f"padded to {basics.info(result)['resolution']}"


def _perspective(image, p):
    result = geometry.warp_perspective(
        image, p["points"], p["width"], p["height"], p["border_value"]
    )
    return result, f"warped to {basics.info(result)['resolution']}"


def _in_range(image, p):
    mask = color.in_range(image, p["lower"], p["upper"], p["colorspace"])
    coverage = 100.0 * float(mask.mean()) / 255.0
    return mask, f"mask coverage: {coverage:.1f}%"


def _split(image, p):
    names = color.channel_names(image)
    channels = [basics.to_bgr(channel) for channel in color.split_channels(image)]
    preview = utils.compose_row(channels, labels=names)
    return preview, f"channels: {len(channels)}"


def _blend(image, p):
    other = io.load_image(p["other"])
    return compose.blend(image, other, p["alpha"]), f"blended with {p['other']}"


def _bitwise(image, p):
    other = io.load_image(p["other"])
    result = compose.bitwise(image, other, p["bitwise_op"])
    return result, f"bitwise {p['bitwise_op']} with {p['other']}"


def _watermark(image, p):
    result = compose.watermark(
        image,
        p["text"],
        p["position"],
        p["text_scale"],
        p["opacity"],
        p["color"],
    )
    return result, f"watermark: {p['text']}"


def _noise(image, p):
    result = noise.add_noise(image, p["kind"], p["level"], p["seed"])
    return result, f"noise: {p['kind']} (level {p['level']})"


def _template_match(image, p):
    template = io.load_image(p["template"])
    result = features.template_match(
        image, template, p["match_threshold"], p["match_method"]
    )
    return result, f"template: {p['template']}"


def _feature_match(image, p):
    other = io.load_image(p["other"])
    result = features.match_features(image, other, p["max_features"], p["ratio"])
    return result, f"feature matching with {p['other']}"


def _grabcut(image, p):
    return segment.grabcut(image, p["rect"], p["iterations"]), "grabcut foreground extracted"


def _source_list(value):
    """Accept 'a.jpg,b.jpg', a list of sources, or one already-loaded image."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _stitch(image, p):
    others = [io.load_image(source) for source in _source_list(p["others"])]
    result = stitch.stitch([image] + others, p["stitch_mode"])
    size = basics.info(result)["resolution"]
    return result, f"stitched {1 + len(others)} images -> {size}"


def _metrics(image, p):
    reference = io.load_image(p["reference"])
    summary = "\n".join(
        [
            f"MSE  : {analysis.mse(image, reference):.2f}",
            f"PSNR : {analysis.psnr(image, reference):.2f} dB",
            f"SSIM : {analysis.ssim(image, reference):.4f}",
        ]
    )
    return None, summary


def _stats(image, p):
    return None, analysis.format_stats(analysis.image_stats(image))


def _contour_stats(image, p):
    rows = analysis.contour_stats(image, p["min_area"])
    lines = [f"contours: {len(rows)}"]
    for index, row in enumerate(rows[:10], start=1):
        x, y, w, h = row["bbox"]
        cx, cy = row["centroid"]
        lines.append(
            f"  #{index}: area={row['area']:.0f} "
            f"bbox=({x},{y},{w},{h}) centroid=({cx:.1f},{cy:.1f})"
        )
    if len(rows) > 10:
        lines.append(f"  ... and {len(rows) - 10} more")
    return None, "\n".join(lines)


def _exif(image, p):
    source = p.get("_source")
    if not source or str(source).lower().startswith(("http://", "https://")):
        return None, "EXIF needs a local source file"
    return None, analysis.format_exif(analysis.exif_data(source))


def _compress(image, p):
    decoded, size, score = analysis.compress(image, p["jpeg_quality"])
    summary = (
        f"JPEG quality {p['jpeg_quality']}: {size / 1024.0:.1f} KB, "
        f"PSNR {score:.2f} dB"
    )
    return decoded, summary


def _face(image, p):
    result, faces = ml.detect_faces(
        image, p["scale_factor"], p["min_neighbors"], p["min_size"]
    )
    return result, f"faces found: {len(faces)}"


def _qr(image, p):
    result, texts = ml.detect_qr(image)
    if not texts:
        return result, "no QR code decoded"
    return result, "QR: " + " | ".join(texts)


def _inpaint(image, p):
    result = ml.inpaint(
        image, p["mask"], p["rect"], p["inpaint_radius"], p["inpaint_method"]
    )
    return result, "inpainted"


def _ocr(image, p):
    result, lines = ml.ocr(image, p["lang"], p["gpu"])
    return result, ("OCR: " + " | ".join(lines)) if lines else "no text found"


def _remove_bg(image, p):
    result, message = ml.remove_background(image)
    return result, message


def _detect(image, p):
    result, labels = ml.detect_objects(image, p["model"], p["conf"])
    return result, ("objects: " + ", ".join(labels)) if labels else "no objects found"


def _classify(image, p):
    predictions = ml.classify(image, p["model_path"], p["top_k"])
    lines = [f"  {name}: {probability * 100.0:.1f}%" for name, probability in predictions]
    return None, "predictions:\n" + "\n".join(lines)


def _superres(image, p):
    result = ml.super_resolve(image, p["sr_scale"], p["model_path"])
    return result, (
        f"upscaled {basics.info(image)['resolution']} -> "
        f"{basics.info(result)['resolution']}"
    )


def _build_operations():
    registered = [
        Op(
            "info",
            "show resolution, channels and bit depth",
            lambda image, p: (None, _format_info(basics.info(image))),
        ),
        Op("gray", "convert to grayscale", lambda image, p: (basics.to_gray(image), "")),
        Op(
            "resize",
            "resize with --width/--height/--scale",
            _resize,
            (
                Param("width", "int", None, "target width"),
                Param("height", "int", None, "target height"),
                Param("scale", "float", None, "scale factor, e.g. 0.5"),
                Param(
                    "keep_aspect",
                    "bool",
                    True,
                    "fit inside width x height (--no-keep-aspect stretches)",
                ),
            ),
        ),
        Op(
            "blur",
            "gaussian blur",
            lambda image, p: (filters.gaussian_blur(image, p["ksize"], p["sigma"]), ""),
            (
                Param("ksize", "int", 5, "kernel size (made odd)"),
                Param("sigma", "float", 0.0, "gaussian sigma (0 = auto)"),
            ),
        ),
        Op(
            "median",
            "median blur",
            lambda image, p: (filters.median_blur(image, p["ksize"]), ""),
            (Param("ksize", "int", 5, "kernel size (made odd)"),),
        ),
        Op(
            "denoise",
            "non-local means denoising",
            lambda image, p: (filters.denoise(image, p["strength"]), ""),
            (Param("strength", "int", 10, "denoise strength"),),
        ),
        Op(
            "sharpen",
            "unsharp mask sharpening",
            lambda image, p: (filters.sharpen(image, p["amount"], p["radius"]), ""),
            (
                Param("amount", "float", 1.0, "sharpen amount"),
                Param("radius", "float", 3.0, "blur radius for the mask"),
            ),
        ),
        Op(
            "brightness",
            "adjust brightness / contrast",
            lambda image, p: (
                enhance.adjust_brightness_contrast(
                    image, p["brightness"], p["contrast"]
                ),
                "",
            ),
            (
                Param("brightness", "int", 0, "additive brightness"),
                Param("contrast", "float", 1.0, "contrast multiplier"),
            ),
        ),
        Op(
            "equalize",
            "global histogram equalization",
            lambda image, p: (enhance.equalize_hist(image), ""),
        ),
        Op(
            "clahe",
            "adaptive histogram equalization",
            lambda image, p: (enhance.clahe(image, p["clip"], p["tile"]), ""),
            (
                Param("clip", "float", 2.0, "CLAHE clip limit"),
                Param("tile", "int", 8, "CLAHE tile grid size"),
            ),
        ),
        Op(
            "canny",
            "canny edge detection",
            lambda image, p: (edges.canny(image, p["low"], p["high"]), ""),
            (
                Param("low", "int", 100, "low threshold"),
                Param("high", "int", 200, "high threshold"),
            ),
        ),
        Op(
            "sobel",
            "sobel gradient magnitude",
            lambda image, p: (edges.sobel(image, p["ksize"]), ""),
            (Param("ksize", "int", 3, "sobel kernel size (3, 5 or 7)"),),
        ),
        Op(
            "threshold",
            "binarize the image",
            _threshold,
            (
                Param(
                    "method",
                    "choice",
                    "otsu",
                    "threshold method",
                    ("adaptive", "binary", "otsu"),
                ),
                Param("value", "int", 127, "value for binary threshold"),
                Param("block", "int", 11, "adaptive threshold block size"),
                Param("c_value", "float", 2.0, "adaptive threshold constant"),
            ),
        ),
        Op(
            "contours",
            "find and draw contours",
            _contours,
            (Param("min_area", "float", 0.0, "ignore smaller contours"),),
        ),
        Op(
            "morph",
            "morphology: dilate / erode / open / close",
            _morph,
            (
                Param(
                    "morph",
                    "choice",
                    "dilate",
                    "morphology operation",
                    ("dilate", "erode", "open", "close"),
                ),
                Param("kernel", "int", 3, "structuring element size"),
                Param("iterations", "int", 1, "number of iterations"),
            ),
        ),
        Op(
            "crop",
            "cut out a rectangle",
            _crop,
            (
                Param("x", "int", 0, "left offset"),
                Param("y", "int", 0, "top offset"),
                Param("width", "int", None, "crop width", required=True),
                Param("height", "int", None, "crop height", required=True),
            ),
        ),
        Op(
            "rotate",
            "rotate the image by an angle",
            lambda image, p: (
                geometry.rotate(image, p["angle"], p["expand"], p["border_value"]),
                f"rotated {p['angle']} deg",
            ),
            (
                Param(
                    "angle",
                    "float",
                    None,
                    "counter-clockwise angle in degrees",
                    required=True,
                ),
                Param("expand", "bool", False, "grow canvas so nothing is cut off"),
                Param("border_value", "int", 0, "fill value for empty border"),
            ),
        ),
        Op(
            "flip",
            "flip horizontally / vertically",
            lambda image, p: (
                geometry.flip(image, p["direction"]),
                f"flipped {p['direction']}",
            ),
            (
                Param(
                    "direction",
                    "choice",
                    "horizontal",
                    "flip direction",
                    tuple(geometry.FLIP_DIRECTIONS),
                ),
            ),
        ),
        Op(
            "pad",
            "add a border around the image",
            _pad,
            (
                Param("left", "int", 0, "border on the left"),
                Param("top", "int", 0, "border on the top"),
                Param("right", "int", 0, "border on the right"),
                Param("bottom", "int", 0, "border on the bottom"),
                Param("pad_value", "int", 255, "fill value for constant mode"),
                Param(
                    "pad_mode",
                    "choice",
                    "constant",
                    "border mode",
                    tuple(geometry.PAD_MODES),
                ),
            ),
        ),
        Op(
            "perspective",
            "flatten a quadrilateral (4 corners) into a rectangle",
            _perspective,
            (
                Param(
                    "points",
                    "str",
                    None,
                    "four corners x1,y1,x2,y2,x3,y3,x4,y4",
                    required=True,
                ),
                Param("width", "int", None, "output width (auto if omitted)"),
                Param("height", "int", None, "output height (auto if omitted)"),
                Param("border_value", "int", 0, "fill value for empty border"),
            ),
        ),
        Op(
            "hsv",
            "convert to HSV colour space",
            lambda image, p: (color.to_hsv(image), ""),
        ),
        Op(
            "inrange",
            "colour range mask (like cv2.inRange)",
            _in_range,
            (
                Param(
                    "lower",
                    "str",
                    None,
                    "lower bound like 0,100,100 (H,S,V)",
                    required=True,
                ),
                Param(
                    "upper",
                    "str",
                    None,
                    "upper bound like 10,255,255",
                    required=True,
                ),
                Param(
                    "colorspace",
                    "choice",
                    "hsv",
                    "colour space of the bounds",
                    ("bgr", "hsv"),
                ),
            ),
        ),
        Op(
            "split",
            "show colour channels side by side",
            _split,
            (),
        ),
        Op(
            "histogram",
            "plot the intensity histogram",
            lambda image, p: (color.histogram_plot(image, p["hist_mode"]), ""),
            (
                Param(
                    "hist_mode",
                    "choice",
                    "rgb",
                    "histogram type",
                    ("gray", "rgb"),
                ),
            ),
        ),
        Op(
            "blend",
            "blend with another image",
            _blend,
            (
                Param(
                    "other",
                    "str",
                    None,
                    "second image path or URL",
                    required=True,
                ),
                Param("alpha", "float", 0.5, "weight of the second image (0-1)"),
            ),
        ),
        Op(
            "bitwise",
            "bitwise AND / OR / XOR with another image",
            _bitwise,
            (
                Param(
                    "other",
                    "str",
                    None,
                    "second image path or URL",
                    required=True,
                ),
                Param(
                    "bitwise_op",
                    "choice",
                    "and",
                    "bitwise operation",
                    ("and", "or", "xor"),
                ),
            ),
        ),
        Op(
            "watermark",
            "draw a semi-transparent text watermark",
            _watermark,
            (
                Param("text", "str", None, "watermark text", required=True),
                Param(
                    "position",
                    "choice",
                    "bottom-right",
                    "where to place the text",
                    compose.POSITIONS,
                ),
                Param("text_scale", "float", 0.7, "font scale"),
                Param("opacity", "float", 0.5, "0 = invisible, 1 = solid"),
                Param("color", "str", "255,255,255", "r,g,b or colour name"),
            ),
        ),
        Op(
            "noise",
            "add synthetic noise (gaussian / salt_pepper / speckle)",
            _noise,
            (
                Param("kind", "choice", "gaussian", "noise type", noise.NOISE_KINDS),
                Param("level", "float", 25.0, "noise strength"),
                Param("seed", "int", 0, "random seed"),
            ),
        ),
        Op(
            "hough-lines",
            "detect straight lines (Hough transform)",
            lambda image, p: (
                features.hough_lines(
                    image, p["lines_threshold"], p["min_length"], p["max_gap"]
                ),
                "hough lines drawn",
            ),
            (
                Param("lines_threshold", "int", 80, "accumulator threshold"),
                Param("min_length", "int", 50, "minimum line length"),
                Param("max_gap", "int", 10, "maximum gap between segments"),
            ),
        ),
        Op(
            "hough-circles",
            "detect circles (Hough transform)",
            lambda image, p: (
                features.hough_circles(
                    image,
                    p["dp"],
                    p["min_dist"],
                    p["param1"],
                    p["param2"],
                    p["min_radius"],
                    p["max_radius"],
                ),
                "circles drawn",
            ),
            (
                Param("dp", "float", 1.2, "accumulator resolution ratio"),
                Param("min_dist", "int", 30, "minimum distance between centres"),
                Param("param1", "int", 100, "Canny high threshold"),
                Param("param2", "int", 30, "accumulator threshold"),
                Param("min_radius", "int", 10, "minimum radius"),
                Param("max_radius", "int", 100, "maximum radius"),
            ),
        ),
        Op(
            "corners",
            "detect corner points (Shi-Tomasi)",
            lambda image, p: (
                features.corners(
                    image, p["max_corners"], p["quality"], p["min_distance"]
                ),
                "corners marked",
            ),
            (
                Param("max_corners", "int", 100, "max corners to return"),
                Param("quality", "float", 0.01, "quality level (0-1)"),
                Param("min_distance", "int", 10, "minimum distance between corners"),
            ),
        ),
        Op(
            "template-match",
            "find a template image inside the image",
            _template_match,
            (
                Param(
                    "template",
                    "str",
                    None,
                    "template image path or URL",
                    required=True,
                ),
                Param(
                    "match_method",
                    "choice",
                    "ccoeff_normed",
                    "matching method",
                    tuple(features.MATCH_METHODS),
                ),
                Param("match_threshold", "float", 0.8, "minimum confidence (0-1)"),
            ),
        ),
        Op(
            "feature-match",
            "ORB feature matching with another image",
            _feature_match,
            (
                Param(
                    "other",
                    "str",
                    None,
                    "second image path or URL",
                    required=True,
                ),
                Param("max_features", "int", 500, "max ORB features"),
                Param("ratio", "float", 0.75, "Lowe ratio test"),
            ),
        ),
        Op(
            "kmeans",
            "k-means colour quantization",
            lambda image, p: (
                segment.kmeans_quantize(image, p["colors"], p["attempts"]),
                f"quantized to {p['colors']} colours",
            ),
            (
                Param("colors", "int", 5, "number of colours"),
                Param("attempts", "int", 3, "k-means attempts"),
            ),
        ),
        Op(
            "grabcut",
            "GrabCut foreground extraction",
            _grabcut,
            (
                Param(
                    "rect",
                    "str",
                    None,
                    "foreground rectangle x,y,w,h (default: 10% margin)",
                ),
                Param("iterations", "int", 1, "grabcut iterations"),
            ),
        ),
        Op(
            "watershed",
            "marker-based watershed segmentation",
            lambda image, p: (
                segment.watershed(image, p["marker_threshold"]),
                "watershed boundaries drawn",
            ),
            (
                Param(
                    "marker_threshold",
                    "float",
                    0.5,
                    "distance-transform ratio for sure foreground",
                ),
            ),
        ),
        Op(
            "fft",
            "frequency-domain low-pass / high-pass filter",
            lambda image, p: (
                freq.fft_filter(image, p["fft_kind"], p["fft_radius"]),
                f"fft {p['fft_kind']}",
            ),
            (
                Param(
                    "fft_kind",
                    "choice",
                    "lowpass",
                    "filter type",
                    freq.FFT_KINDS,
                ),
                Param("fft_radius", "int", 30, "cut-off radius in pixels"),
            ),
        ),
        Op(
            "stitch",
            "stitch images into a panorama",
            _stitch,
            (
                Param(
                    "others",
                    "str",
                    None,
                    "comma-separated extra image paths",
                    required=True,
                ),
                Param(
                    "stitch_mode",
                    "choice",
                    "panorama",
                    "stitching mode",
                    stitch.STITCH_MODES,
                ),
            ),
        ),
        Op(
            "metrics",
            "compare with a reference image (MSE / PSNR / SSIM)",
            _metrics,
            (
                Param(
                    "reference",
                    "str",
                    None,
                    "reference image path or URL",
                    required=True,
                ),
            ),
        ),
        Op("stats", "pixel statistics (mean, std, min, max)", _stats),
        Op(
            "contour-stats",
            "contour area, bounding box and centroid",
            _contour_stats,
            (Param("min_area", "float", 0.0, "ignore smaller contours"),),
        ),
        Op("exif", "read EXIF metadata from the source file", _exif),
        Op(
            "compress",
            "JPEG round-trip: file size and PSNR",
            _compress,
            (Param("jpeg_quality", "int", 75, "JPEG quality (1-100)"),),
        ),
        Op(
            "compress-chart",
            "plot JPEG size / PSNR against quality",
            lambda image, p: (analysis.compression_chart(image), ""),
        ),
        Op(
            "face",
            "detect frontal faces (Haar cascade, no extra deps)",
            _face,
            (
                Param("scale_factor", "float", 1.1, "scale pyramid factor"),
                Param("min_neighbors", "int", 5, "min neighbours per face"),
                Param("min_size", "int", 30, "minimum face size in pixels"),
            ),
        ),
        Op(
            "qr",
            "decode QR codes",
            _qr,
        ),
        Op(
            "inpaint",
            "remove a masked region and fill it in",
            _inpaint,
            (
                Param("mask", "str", None, "binary mask image path"),
                Param("rect", "str", None, "rectangle x,y,w,h to inpaint"),
                Param("inpaint_radius", "int", 3, "inpaint neighbourhood radius"),
                Param(
                    "inpaint_method",
                    "choice",
                    "telea",
                    "inpaint algorithm",
                    ("ns", "telea"),
                ),
            ),
        ),
        Op(
            "ocr",
            "read text with EasyOCR (needs easyocr)",
            _ocr,
            (
                Param("lang", "str", "en", "comma-separated languages, e.g. en,bn"),
                Param("gpu", "bool", False, "use GPU if available"),
            ),
        ),
        Op(
            "remove-bg",
            "cut out the subject (rembg, GrabCut fallback)",
            _remove_bg,
        ),
        Op(
            "detect",
            "YOLO object detection (needs ultralytics)",
            _detect,
            (
                Param("model", "str", "yolov8n.pt", "YOLO model name or path"),
                Param("conf", "float", 0.25, "confidence threshold"),
            ),
        ),
        Op(
            "classify",
            "ImageNet classification (needs onnxruntime)",
            _classify,
            (
                Param("model_path", "str", None, "ONNX model path (default: MobileNetV2)"),
                Param("top_k", "int", 5, "number of predictions"),
            ),
        ),
        Op(
            "superres",
            "2x super-resolution (needs opencv-contrib-python)",
            _superres,
            (
                Param("sr_scale", "int", 2, "upscale factor (only 2 supported)"),
                Param("model_path", "str", None, "FSRCNN .pb model path"),
            ),
        ),
    ]
    return {op.name: op for op in registered}


OPERATIONS = _build_operations()


def coerce_value(param, value):
    if param.kind == "int":
        return int(value)
    if param.kind == "float":
        return float(value)
    if param.kind == "bool":
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"invalid boolean for {param.name}: {value!r}")
        return bool(value)
    if param.kind == "choice":
        text = str(value)
        if text not in param.choices:
            raise ValueError(
                f"{param.name} must be one of {param.choices}, got {value!r}"
            )
        return text
    return value


def resolve_params(declared, raw):
    """Fill defaults, coerce types and validate explicitly given values."""
    allowed = {param.name for param in declared}
    unknown = [key for key in raw if key not in allowed and not key.startswith("_")]
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(sorted(unknown))}")

    resolved = {}
    for param in declared:
        value = raw.get(param.name)
        if value is None:
            if param.required:
                flag = param.name.replace("_", "-")
                raise ValueError(f"missing required option --{flag}")
            value = param.default
        if value is None:
            resolved[param.name] = None
            continue
        resolved[param.name] = coerce_value(param, value)

    for key, value in raw.items():
        if key.startswith("_"):
            resolved[key] = value
    return resolved


def run_named(name, image, explicit=None, source=None, strict=False):
    """Run one named operation with explicit (possibly partial) parameters.

    ``strict=True`` rejects parameters the operation does not declare (used
    by :func:`run_operation`); the CLI passes ``strict=False`` because all
    flags of all operations share one parser.
    """
    try:
        op = OPERATIONS[name]
    except KeyError:
        raise ValueError(f"unknown operation {name!r} (run --ops to see the list)") from None

    raw = dict(explicit or {})
    if not strict:
        allowed = {param.name for param in op.params}
        raw = {key: value for key, value in raw.items() if key in allowed}
    if source is not None:
        raw["_source"] = source
    params = resolve_params(op.params, raw)
    return op.handler(image, params)


def run_operation(name, image, params=None, source=None):
    """Run one operation from any front-end (CLI, Colab, UI)."""
    return run_named(name, image, params or {}, source=source, strict=True)


def run_op(name, image, **params):
    """Convenience wrapper that returns only the result image."""
    result, _ = run_operation(name, image, params)
    return result


def collect_flag_specs(*registries):
    """Merge parameters of many operations into one CLI/UI spec.

    A shared parameter name must keep the same type and choices everywhere;
    defaults may differ per operation, because they are resolved per op.
    """
    specs = {}
    for registry in registries:
        for op in registry.values():
            for param in op.params:
                existing = specs.get(param.name)
                if existing is None:
                    specs[param.name] = param
                    continue
                if existing.kind != param.kind:
                    raise ValueError(
                        f"option --{param.name} is defined with two different types"
                    )
                if param.kind == "choice" and set(existing.choices) != set(
                    param.choices
                ):
                    raise ValueError(
                        f"option --{param.name} has conflicting choices"
                    )
                if param.kind == "bool" and bool(existing.default) != bool(
                    param.default
                ):
                    raise ValueError(
                        f"option --{param.name} is a bool with conflicting defaults"
                    )
    return specs

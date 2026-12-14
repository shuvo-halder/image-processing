"""Central operation registry.

One place describes every operation, its parameters and how to run it.
The CLI (``improc/cli.py``), the Colab notebooks and the Gradio UI all read
from this registry, so a new operation is added once and appears everywhere.
"""

from dataclasses import dataclass
from typing import Any, Callable

from . import basics, edges, enhance, filters, morph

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
    ]
    return {op.name: op for op in registered}


OPERATIONS = _build_operations()


def _coerce(param, value):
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
    return str(value)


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
        resolved[param.name] = _coerce(param, value)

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

"""Checks for the central operation registry."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from improc import ops
from improc.io import load_image


def sample_image():
    return load_image(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Fundamentals & Pixel Operations",
            "image.jpg",
        )
    )


def extra_params(image):
    return {
        "resize": {"width": 80},
        "crop": {"width": 40, "height": 30},
        "rotate": {"angle": 15},
        "perspective": {"points": "10,10,550,10,550,350,10,350"},
        "inrange": {"lower": "0,0,0", "upper": "255,255,255"},
        "pad": {"left": 5},
        "blend": {"other": image},
        "bitwise": {"other": image},
        "watermark": {"text": "hi"},
        "template-match": {"template": image},
        "feature-match": {"other": image},
        "stitch": {"others": image},
        "metrics": {"reference": image},
        "inpaint": {"rect": "50,50,100,80"},
    }


# Heavy / optional operations are skipped in the generic loop; they need
# model downloads or extra packages and have their own checks.
OPTIONAL = {"stitch", "ocr", "detect", "classify", "superres", "remove-bg"}


def test_every_operation_runs():
    image = sample_image()
    extra = extra_params(image)
    for name in ops.OPERATIONS:
        if name in OPTIONAL:
            continue
        result, summary = ops.run_operation(name, image, extra.get(name))
        assert result is None or isinstance(result, np.ndarray), name
        assert isinstance(summary, str), name


def test_defaults_resolve_per_operation():
    # same --ksize flag, different defaults for blur (5) and sobel (3)
    image = sample_image()
    blur_default, _ = ops.run_operation("blur", image)
    blur_custom, _ = ops.run_operation("blur", image, {"ksize": 3})
    assert blur_default.shape == blur_custom.shape

    from improc import filters

    expected = filters.median_blur(image, 5)
    default, _ = ops.run_operation("median", image)
    assert np.array_equal(default, expected), "median should default to ksize=5"


def test_unknown_operation_and_parameter():
    image = sample_image()
    for name in ("nope", ""):
        try:
            ops.run_operation(name, image)
        except ValueError as exc:
            assert "unknown operation" in str(exc)
        else:
            raise AssertionError("unknown operation should raise")

    try:
        ops.run_operation("gray", image, {"ksize": 3})
    except ValueError as exc:
        assert "unknown parameter" in str(exc)
    else:
        raise AssertionError("unknown parameter should raise")


def test_required_parameter():
    image = sample_image()
    try:
        ops.run_operation("resize", image)
    except ValueError as exc:
        assert "width" in str(exc) or "height" in str(exc)
    else:
        raise AssertionError("resize without size should raise")


def test_collect_flag_specs():
    specs = ops.collect_flag_specs(ops.OPERATIONS)
    assert "ksize" in specs and specs["ksize"].kind == "int"
    assert "keep_aspect" in specs and specs["keep_aspect"].default is True
    assert "method" in specs and "otsu" in specs["method"].choices


def main():
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_")
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nall {len(tests)} registry checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

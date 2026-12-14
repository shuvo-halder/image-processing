"""Checks for Phase 1 operations: geometry, colour, compose and noise."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import run_tests

from improc import basics, color, compose, geometry, noise, ops


def sample_image():
    image = np.full((60, 80, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (50, 40), (255, 255, 255), -1)
    return image


def test_crop():
    image = sample_image()
    cropped = geometry.crop(image, 10, 10, 20, 15)
    assert cropped.shape == (15, 20, 3)
    assert np.array_equal(cropped, image[10:25, 10:30])
    for bad in ((0, 0, 0, 10), (-1, 0, 10, 10), (100, 0, 10, 10)):
        try:
            geometry.crop(image, *bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"crop{bad} should raise")


def test_rotate():
    image = sample_image()
    assert geometry.rotate(image, 0).shape == image.shape
    rotated = geometry.rotate(image, 90, expand=True)
    assert rotated.shape[:2] == (80, 60), rotated.shape
    assert geometry.rotate(image, 45).shape == image.shape


def test_flip():
    image = sample_image()
    assert np.array_equal(geometry.flip(image, "horizontal"), image[:, ::-1])
    assert np.array_equal(geometry.flip(image, "vertical"), image[::-1, :])
    assert np.array_equal(geometry.flip(image, "both"), image[::-1, ::-1])
    try:
        geometry.flip(image, "sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid flip direction should raise")


def test_pad():
    image = sample_image()
    padded = geometry.pad(image, left=5, top=3, right=2, bottom=4, border_value=7)
    assert padded.shape[:2] == (60 + 3 + 4, 80 + 5 + 2)
    assert tuple(padded[0, 0]) == (7, 7, 7)
    assert np.array_equal(padded[3:63, 5:85], image)
    try:
        geometry.pad(image)
    except ValueError:
        pass
    else:
        raise AssertionError("pad without any side should raise")


def test_perspective():
    image = sample_image()
    corners = "15,15,65,15,65,45,15,45"
    warped = geometry.warp_perspective(image, corners, width=50, height=30)
    assert warped.shape == (30, 50, 3)
    auto = geometry.warp_perspective(image, corners)
    assert abs(auto.shape[0] - 30) <= 1 and abs(auto.shape[1] - 50) <= 1
    ordered = geometry.order_points(geometry.parse_points("65,45,15,15,65,15,15,45"))
    assert tuple(ordered[0]) == (15.0, 15.0)
    assert tuple(ordered[2]) == (65.0, 45.0)
    for bad in ("1,2,3", "a,b,c,d,e,f,g,h"):
        try:
            geometry.parse_points(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_points({bad!r}) should raise")


def test_in_range():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[5:15, 5:15] = (0, 0, 255)  # pure red in BGR
    mask = color.in_range(image, "0,150,150", "10,255,255", "hsv")
    assert mask.ndim == 2 and set(np.unique(mask)) <= {0, 255}
    assert mask[10, 10] == 255
    assert mask[0, 0] == 0
    bgr_mask = color.in_range(image, "0,0,200", "50,50,255", "bgr")
    assert bgr_mask[10, 10] == 255
    try:
        color.in_range(image, "0,100", "10,200,200")
    except ValueError:
        pass
    else:
        raise AssertionError("short range should raise")


def test_channels_and_histogram():
    image = sample_image()
    channels = color.split_channels(image)
    assert len(channels) == 3 and all(ch.ndim == 2 for ch in channels)
    assert np.array_equal(color.select_channel(image, 2), image[:, :, 2])
    assert color.channel_names(image) == ("Blue", "Green", "Red")
    try:
        color.select_channel(image, 5)
    except ValueError:
        pass
    else:
        raise AssertionError("bad channel index should raise")

    plot = color.histogram_plot(image, "rgb")
    assert plot.ndim == 3 and plot.shape[0] > 100 and plot.shape[1] > 100
    gray_plot = color.histogram_plot(image, "gray")
    assert gray_plot.ndim == 3


def test_color_parse():
    assert compose.parse_color("red") == (0, 0, 255)
    assert compose.parse_color("255,0,0") == (0, 0, 255)
    assert compose.parse_color("0, 255, 0") == (0, 255, 0)
    try:
        compose.parse_color("not-a-colour")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid colour should raise")


def test_blend_and_bitwise():
    image = sample_image()
    blended = compose.blend(image, image, 0.5)
    assert np.array_equal(blended, image)
    dark = np.zeros_like(image)
    assert np.array_equal(compose.blend(image, dark, 0.0), image)
    assert np.array_equal(compose.blend(image, dark, 1.0), dark)

    other = np.full_like(image, 15)
    assert np.array_equal(compose.bitwise(image, image, "and"), image)
    assert np.array_equal(compose.bitwise(image, other, "and"), np.bitwise_and(image, other))
    assert np.array_equal(compose.bitwise(image, other, "xor"), np.bitwise_xor(image, other))

    smaller = basics.resize(image, width=30, height=20)
    assert compose.blend(image, smaller).shape == image.shape


def test_watermark():
    image = sample_image()
    marked = compose.watermark(image, "TEST", "center", 0.8, 0.7, "yellow")
    assert marked.shape == image.shape
    assert not np.array_equal(marked, image)
    transparent = compose.watermark(image, "TEST", opacity=0.0)
    assert np.array_equal(transparent, image)
    try:
        compose.watermark(image, "x", position="nowhere")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid position should raise")

    lines = compose.wrap_text("this is a fairly long line of text", 120, 0.7, 2)
    assert len(lines) > 1 and " ".join(lines) == "this is a fairly long line of text"


def test_noise():
    image = sample_image()
    a = noise.add_noise(image, "gaussian", 20, seed=1)
    b = noise.add_noise(image, "gaussian", 20, seed=1)
    c = noise.add_noise(image, "gaussian", 20, seed=2)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.shape == image.shape and a.dtype == np.uint8

    heavy = noise.add_noise(image, "salt_pepper", 100, seed=0)
    assert set(np.unique(heavy)) <= {0, 255}

    speckle = noise.add_noise(image, "speckle", 30, seed=0)
    assert speckle.shape == image.shape
    try:
        noise.add_noise(image, "unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown noise kind should raise")


def test_registry_phase1():
    image = sample_image()
    result, summary = ops.run_operation("crop", image, {"width": 30, "height": 20})
    assert result.shape == (20, 30, 3)
    mask, summary = ops.run_operation("inrange", image, {"lower": "0,0,0", "upper": "255,255,255"})
    assert mask.ndim == 2
    noise_img = ops.run_op("noise", image, kind="salt_pepper", level=50)
    assert noise_img.shape == image.shape


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))

"""Quick self-checks for the improc package.

Run with:  python tests/test_core.py
No pytest needed — plain asserts on synthetic images.
"""

import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from improc import basics, edges, enhance, filters, io, morph, utils


def sample_image():
    """Dark background with one bright rectangle (one obvious contour)."""
    image = np.full((60, 80, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (50, 40), (255, 255, 255), -1)
    return image


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def test_info():
    data = basics.info(sample_image())
    check(data["width"] == 80 and data["height"] == 60, "info size")
    check(data["resolution"] == "80 x 60", "info resolution string")
    check(data["channels"] == 3, "info channels")
    check(data["bit_depth"] == 8, "info bit depth")


def test_gray_and_bgr():
    gray = basics.to_gray(sample_image())
    check(gray.ndim == 2, "grayscale should be 2D")
    check(basics.to_bgr(gray).shape[2] == 3, "bgr should have 3 channels")
    check(basics.to_gray(gray).ndim == 2, "grayscale input stays 2D")


def test_resize():
    image = sample_image()
    check(basics.resize(image, width=40, height=30).shape[:2] == (30, 40), "exact resize")
    check(basics.resize(image, width=40, height=40).shape[:2] == (30, 40), "aspect fit")
    check(basics.resize(image, scale=0.5).shape[:2] == (30, 40), "scale resize")
    stretched = basics.resize(image, width=40, height=40, keep_aspect=False)
    check(stretched.shape[:2] == (40, 40), "stretch resize")


def test_filters():
    image = sample_image()
    check(filters.gaussian_blur(image).shape == image.shape, "gaussian shape")
    check(filters.gaussian_blur(image, ksize=4).shape == image.shape, "even ksize fixed")
    check(filters.median_blur(image).shape == image.shape, "median shape")
    check(filters.sharpen(image).shape == image.shape, "sharpen shape")
    check(filters.denoise(image).shape == image.shape, "denoise shape")
    check(filters.bilateral(image).shape == image.shape, "bilateral shape")


def test_enhance():
    image = sample_image()
    check(enhance.equalize_hist(image).shape == image.shape, "equalize shape")
    check(enhance.clahe(image).shape == image.shape, "clahe shape")
    check(enhance.auto_contrast(image).shape == image.shape, "auto contrast shape")
    adjusted = enhance.adjust_brightness_contrast(image, 10, 1.2)
    check(adjusted.shape == image.shape, "brightness shape")


def test_edges():
    image = sample_image()
    check(edges.canny(image).ndim == 2, "canny should be 2D")
    check(edges.sobel(image).ndim == 2, "sobel should be 2D")
    check(edges.laplacian(image).ndim == 2, "laplacian should be 2D")
    for method in edges.THRESHOLD_METHODS:
        output = edges.threshold(image, method)
        check(output.ndim == 2, f"threshold {method} should be 2D")
    check(set(np.unique(edges.threshold(image, "otsu"))) <= {0, 255}, "otsu is binary")


def test_contours():
    image = sample_image()
    found = edges.detect_contours(image)
    check(len(found) == 1, f"expected 1 contour, got {len(found)}")
    check(edges.detect_contours(image, min_area=10_000) == [], "min_area filters")
    drawn = edges.draw_contours(image, found)
    check(drawn.shape == image.shape, "draw contours shape")
    check(edges.contour_areas(found)[0] > 0, "contour area is positive")


def test_morphology():
    binary = edges.threshold(sample_image(), "otsu")
    for op in morph.MORPH_OPS:
        output = morph.morphology(binary, op)
        check(output.shape == binary.shape, f"morph {op} shape")
    # dilation must not reduce the number of white pixels
    check(
        (morph.dilate(binary) > 0).sum() >= (binary > 0).sum(),
        "dilation grows white regions",
    )


def test_side_by_side():
    image = sample_image()
    pair = utils.side_by_side(image, basics.to_gray(image))
    check(pair.shape[0] > image.shape[0], "label bar adds height")
    check(pair.shape[1] > image.shape[1], "pair is wider than one image")
    resized = basics.resize(image, width=40, height=30)
    check(utils.side_by_side(image, resized).shape[1] > 0, "different sizes are padded")


def test_save_load_roundtrip():
    image = sample_image()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "ছবি test.png")  # non-ASCII path (Windows)
        io.save_image(path, image)
        loaded = io.load_image(path)
        check(loaded.shape == image.shape, "roundtrip shape")
        check(np.array_equal(loaded, image), "roundtrip pixels are identical")

        no_extension = os.path.join(folder, "no_ext")
        written = io.save_image(no_extension, image)
        check(written.endswith(".png"), "missing extension becomes .png")


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nall {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Checks for Phase 2: features, segmentation, FFT, stitching and analysis."""

import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import run_tests

from improc import analysis, features, freq, ops, segment, stitch


def sample_image():
    image = np.full((60, 80, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (50, 40), (255, 255, 255), -1)
    return image


def test_hough_and_corners():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(image, (60, 60), 30, (255, 255, 255), 2)
    cv2.line(image, (5, 110), (115, 110), (255, 255, 255), 2)

    lines = features.hough_lines(image, threshold=30, min_length=30)
    assert lines.shape == image.shape and not np.array_equal(lines, image)
    circles = features.hough_circles(image, min_dist=20, param2=15, min_radius=20, max_radius=45)
    assert circles.shape == image.shape
    marked = features.corners(sample_image(), max_corners=20)
    assert marked.shape == sample_image().shape
    assert not np.array_equal(marked, sample_image())


def test_template_match():
    rng = np.random.default_rng(0)
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    patch = rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)
    image[15:27, 20:32] = patch

    result = features.template_match(image, patch, 0.8)
    assert result.shape == image.shape
    assert not np.array_equal(result, image), "a match box should be drawn"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray_result = features.template_match(gray, gray_patch)
    assert gray_result.shape[:2] == gray.shape and gray_result.ndim == 3

    try:
        features.template_match(image, patch, method="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid match method should raise")


def test_feature_match():
    image = sample_image()
    canvas = features.match_features(image, image)
    assert canvas.shape[0] == image.shape[0]
    assert canvas.shape[1] == image.shape[1] * 2
    assert canvas.ndim == 3


def test_segmentation():
    image = sample_image()
    quantized = segment.kmeans_quantize(image, colors=2)
    assert quantized.shape == image.shape
    assert len(np.unique(quantized.reshape(-1, 3), axis=0)) <= 3
    try:
        segment.kmeans_quantize(image, colors=1)
    except ValueError:
        pass
    else:
        raise AssertionError("colors=1 should raise")

    card = np.zeros((100, 100, 3), dtype=np.uint8)
    card[30:70, 30:70] = (200, 200, 200)
    cutout = segment.grabcut(card, iterations=3)
    assert cutout.shape == card.shape
    assert cutout[0, 0].tolist() == [0, 0, 0], "background should be black"
    assert cutout.sum() > 0, "foreground should remain"

    for bad in ("1,2,3", "a,b,c,d"):
        try:
            segment.parse_rect(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_rect({bad!r}) should raise")

    circles = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(circles, (40, 60), 25, (255, 255, 255), -1)
    cv2.circle(circles, (85, 60), 25, (255, 255, 255), -1)
    segmented = segment.watershed(circles)
    assert segmented.shape == circles.shape


def test_fft():
    image = sample_image()
    low = freq.fft_filter(image, "lowpass", 20)
    high = freq.fft_filter(image, "highpass", 20)
    assert low.ndim == 2 and low.dtype == np.uint8
    assert low.shape == image.shape[:2] == high.shape
    assert not np.array_equal(low, high)
    try:
        freq.fft_filter(image, "bandpass")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid fft kind should raise")


def test_stitch_errors():
    image = sample_image()
    try:
        stitch.stitch([image])
    except ValueError as exc:
        assert "two images" in str(exc)
    else:
        raise AssertionError("single image stitch should raise")
    try:
        stitch.stitch([image, image], mode="bad")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid stitch mode should raise")


def test_metrics():
    image = sample_image()
    other = image.copy()
    other[10:20, 10:20] = 0

    assert analysis.mse(image, image) == 0.0
    assert analysis.psnr(image, image) == float("inf")
    assert analysis.ssim(image, image) == 1.0
    assert analysis.mse(image, other) > 0
    assert analysis.psnr(image, other) < 60
    assert 0.0 < analysis.ssim(image, other) < 1.0

    try:
        analysis.mse(image, image[:10, :10])
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch should raise")


def test_stats_and_contours():
    image = sample_image()
    data = analysis.image_stats(image)
    assert data["width"] == 80 and data["height"] == 60
    assert data["channels"] == 3
    assert data["min"] == 40 and data["max"] == 255
    text = analysis.format_stats(data)
    assert "mean" in text and "80 x 60" in text

    rows = analysis.contour_stats(image)
    assert len(rows) == 1
    row = rows[0]
    assert row["bbox"][:2] == (20, 20)
    assert abs(row["area"] - 20 * 30) < 100
    assert abs(row["centroid"][0] - 35) <= 1 and abs(row["centroid"][1] - 30) <= 1


def test_compress_and_exif():
    image = sample_image()
    decoded, size, score = analysis.compress(image, 75)
    assert decoded.shape == image.shape
    assert size > 0 and np.isfinite(score)

    _, low_size, low_score = analysis.compress(image, 10)
    _, high_size, high_score = analysis.compress(image, 95)
    assert low_size < high_size
    assert low_score < high_score

    chart = analysis.compression_chart(image, qualities=(30, 60, 90))
    assert chart.ndim == 3 and chart.shape[0] > 100

    with tempfile.TemporaryDirectory() as folder:
        plain = os.path.join(folder, "plain.png")
        cv2.imwrite(plain, image)
        assert analysis.exif_data(plain) == {}
        assert "no EXIF" in analysis.format_exif({})

        from PIL import Image

        picture = Image.new("RGB", (16, 16), (10, 20, 30))
        metadata = picture.getexif()
        metadata[271] = "TestMake"
        path = os.path.join(folder, "with_exif.jpg")
        picture.save(path, exif=metadata)
        tags = analysis.exif_data(path)
        assert tags.get("Make") == "TestMake"
        assert "Make: TestMake" in analysis.format_exif(tags)


def test_registry_phase2():
    image = sample_image()
    result, summary = ops.run_operation("stats", image)
    assert result is None and "mean" in summary

    result, summary = ops.run_operation("metrics", image, {"reference": image})
    assert result is None and "inf" in summary

    result, summary = ops.run_operation("compress", image, {"jpeg_quality": 50})
    assert result.shape == image.shape and "JPEG" in summary

    result, summary = ops.run_operation("contour-stats", image)
    assert result is None and "contours: 1" in summary


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))

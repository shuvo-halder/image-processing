"""Checks for Phase 3: built-in ML helpers and optional dependency handling."""

import importlib.util
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import run_tests

from improc import ml, ops


def sample_image():
    image = np.full((80, 80, 3), 50, dtype=np.uint8)
    cv2.rectangle(image, (15, 15), (65, 60), (200, 200, 200), -1)
    return image


def test_capabilities():
    capabilities = ml.capabilities()
    assert capabilities["face"] is True
    assert capabilities["qr"] is True
    assert capabilities["inpaint"] is True
    assert all(isinstance(value, bool) for value in capabilities.values())


def test_face_detection():
    image = sample_image()
    annotated, faces = ml.detect_faces(image)
    assert annotated.shape == image.shape
    assert isinstance(faces, list)
    assert ml.face_boxes(image) == faces
    assert ml.draw_faces(image, []).shape == image.shape


def test_qr_without_code():
    image = sample_image()
    canvas, texts = ml.detect_qr(image)
    assert canvas.shape == image.shape
    assert texts == []


def test_inpaint():
    image = sample_image()
    cleaned = ml.inpaint(image, rect="15,15,50,45")
    assert cleaned.shape == image.shape
    assert not np.array_equal(cleaned, image)

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[15:60, 15:65] = 255
    assert ml.inpaint(image, mask=mask).shape == image.shape

    try:
        ml.inpaint(image)
    except ValueError:
        pass
    else:
        raise AssertionError("inpaint without mask or rect should raise")

    try:
        ml.inpaint(image, rect="0,0,10,10", method="watercolour")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid inpaint method should raise")


def test_missing_dependency_errors():
    image = sample_image()
    if importlib.util.find_spec("easyocr") is None:
        try:
            ml.ocr(image)
        except ValueError as exc:
            assert "easyocr" in str(exc)
        else:
            raise AssertionError("ocr should ask for easyocr")
    if importlib.util.find_spec("ultralytics") is None:
        try:
            ml.detect_objects(image)
        except ValueError as exc:
            assert "ultralytics" in str(exc)
        else:
            raise AssertionError("detect should ask for ultralytics")
    if importlib.util.find_spec("onnxruntime") is None:
        try:
            ml.classify(image)
        except ValueError as exc:
            assert "onnxruntime" in str(exc)
        else:
            raise AssertionError("classify should ask for onnxruntime")
    if not hasattr(cv2, "dnn_superres"):
        try:
            ml.super_resolve(image)
        except ValueError as exc:
            assert "opencv-contrib" in str(exc)
        else:
            raise AssertionError("super_resolve should ask for opencv-contrib")


def test_registry_ml():
    image = sample_image()
    result, summary = ops.run_operation("face", image)
    assert result.shape == image.shape and "faces found" in summary

    result, summary = ops.run_operation("qr", image)
    assert result.shape == image.shape

    result, summary = ops.run_operation("inpaint", image, {"rect": "15,15,50,45"})
    assert result.shape == image.shape

    if importlib.util.find_spec("rembg") is None:
        result, summary = ops.run_operation("remove-bg", image)
        assert result.shape == image.shape
        assert "GrabCut" in summary


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))

"""Optional machine-learning operations.

Heavy dependencies (EasyOCR, rembg, Ultralytics, ONNX Runtime) are imported
lazily, so the core toolkit keeps working without them. Each function raises
a clear ``ValueError`` naming the package to install when it is missing.

Face detection, QR decoding and inpainting only need OpenCV itself.
"""

import importlib.util
import os
import urllib.request

import cv2
import numpy as np

from .basics import to_bgr, to_gray

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "improc")

MOBILENET_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/classification/"
    "mobilenet/model/mobilenetv2-7.onnx"
)
IMAGENET_LABELS_URL = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)
FSRCNN_URL = (
    "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x2.pb"
)

_FACE_CASCADE = None
_OCR_READERS = {}
_YOLO_MODELS = {}
_ONNX_SESSIONS = {}


def _require(module, package):
    try:
        return __import__(module)
    except ImportError as exc:
        raise ValueError(
            f"this operation needs {package} (pip install {package})"
        ) from exc


def _cache_path(filename):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, filename)


def _download(url, path):
    """Download a model file once and reuse the cached copy."""
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:
        raise ValueError(f"could not download model from {url}: {exc}") from exc
    return path


def capabilities():
    """Which optional backends are available in this environment."""
    return {
        "face": True,
        "qr": True,
        "inpaint": True,
        "ocr": importlib.util.find_spec("easyocr") is not None,
        "background": importlib.util.find_spec("rembg") is not None,
        "detect": importlib.util.find_spec("ultralytics") is not None,
        "classify": importlib.util.find_spec("onnxruntime") is not None,
        "superres": hasattr(cv2, "dnn_superres"),
    }


def _face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise ValueError("could not load the Haar face cascade")
        _FACE_CASCADE = cascade
    return _FACE_CASCADE


def face_boxes(image, scale_factor=1.1, min_neighbors=5, min_size=30):
    """Bounding boxes ``(x, y, w, h)`` of frontal faces (Haar cascade)."""
    faces = _face_cascade().detectMultiScale(
        to_gray(image),
        scaleFactor=float(scale_factor),
        minNeighbors=int(min_neighbors),
        minSize=(int(min_size), int(min_size)),
    )
    return [tuple(int(value) for value in box) for box in faces]


def draw_faces(image, faces, thickness=2):
    canvas = to_bgr(image).copy()
    for x, y, w, h in faces:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), thickness)
    return canvas


def detect_faces(image, scale_factor=1.1, min_neighbors=5, min_size=30):
    """Annotated image and the number of faces found."""
    faces = face_boxes(image, scale_factor, min_neighbors, min_size)
    return draw_faces(image, faces), faces


def detect_qr(image):
    """Decode QR codes and outline them. Returns ``(annotated, texts)``."""
    detector = cv2.QRCodeDetector()
    canvas = to_bgr(image).copy()
    texts = []

    decoded = detector.detectAndDecodeMulti(canvas)
    if decoded[0] and decoded[2] is not None:
        for text, corners in zip(decoded[1], decoded[2]):
            cv2.polylines(canvas, [corners.astype(int)], True, (0, 255, 0), 2)
            if text:
                texts.append(str(text))
    else:
        text, corners, _ = detector.detectAndDecode(canvas)
        if corners is not None:
            cv2.polylines(canvas, [corners.astype(int)], True, (0, 255, 0), 2)
        if text:
            texts.append(str(text))
    return canvas, texts


def inpaint(image, mask=None, rect=None, radius=3, method="telea"):
    """Remove a region (mask image or ``rect``) and fill it from its surroundings."""
    if method not in ("telea", "ns"):
        raise ValueError("inpaint method must be 'telea' or 'ns'")

    base = to_bgr(image)
    if mask is not None:
        from .io import load_image

        mask_image = to_gray(load_image(mask))
    elif rect is not None:
        from .segment import parse_rect

        x, y, w, h = parse_rect(rect)
        mask_image = np.zeros(base.shape[:2], dtype=np.uint8)
        mask_image[y : y + h, x : x + w] = 255
    else:
        raise ValueError("inpaint needs a mask image (--mask) or a --rect")

    if mask_image.shape[:2] != base.shape[:2]:
        raise ValueError("mask must have the same size as the image")

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(base, mask_image, float(radius), flag)


def ocr(image, lang="en", gpu=False):
    """Read text with EasyOCR. Returns ``(annotated, text_lines)``."""
    easyocr = _require("easyocr", "easyocr")
    languages = [part.strip() for part in str(lang).split(",") if part.strip()]
    key = (tuple(languages), bool(gpu))
    if key not in _OCR_READERS:
        _OCR_READERS[key] = easyocr.Reader(
            languages, gpu=bool(gpu), verbose=False
        )
    reader = _OCR_READERS[key]

    canvas = to_bgr(image).copy()
    lines = []
    for corners, text, confidence in reader.readtext(canvas):
        points = np.array(corners, dtype=int)
        cv2.polylines(canvas, [points], True, (0, 255, 0), 2)
        if text:
            x = int(points[:, 0].min())
            y = max(14, int(points[:, 1].min()) - 6)
            cv2.putText(
                canvas,
                str(text),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            lines.append(f"{text} ({confidence:.2f})")
    return canvas, lines


def remove_background(image):
    """Cut out the subject. Uses rembg when installed, else GrabCut."""
    if importlib.util.find_spec("rembg") is None:
        from .segment import grabcut

        return grabcut(image), "rembg not installed; used GrabCut fallback"

    from PIL import Image
    from rembg import remove

    rgb = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2RGB)
    result = remove(Image.fromarray(rgb))
    rgba = np.array(result)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), "rembg background removed"


def detect_objects(image, model="yolov8n.pt", conf=0.25):
    """YOLO object detection. Returns ``(annotated, labels)``."""
    ultralytics = _require("ultralytics", "ultralytics")
    if model not in _YOLO_MODELS:
        _YOLO_MODELS[model] = ultralytics.YOLO(model)
    net = _YOLO_MODELS[model]

    canvas = to_bgr(image).copy()
    labels = []
    for result in net.predict(source=canvas, conf=float(conf), verbose=False):
        for box in result.boxes:
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            score = float(box.conf[0])
            name = result.names[int(box.cls[0])]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{name} {score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            labels.append(label)
    return canvas, labels


def _imagenet_labels():
    path = _cache_path("imagenet_classes.txt")
    try:
        _download(IMAGENET_LABELS_URL, path)
        with open(path, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    except Exception:
        return []


def classify(image, model_path=None, top_k=5):
    """ImageNet classification with MobileNetV2 via ONNX Runtime.

    Returns a list of ``(label, probability)`` tuples.
    """
    onnxruntime = _require("onnxruntime", "onnxruntime")
    path = model_path or _download(
        MOBILENET_URL, _cache_path("mobilenetv2-7.onnx")
    )
    if path not in _ONNX_SESSIONS:
        _ONNX_SESSIONS[path] = onnxruntime.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )
    session = _ONNX_SESSIONS[path]

    rgb = cv2.cvtColor(cv2.resize(to_bgr(image), (224, 224)), cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = (tensor - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    tensor = tensor.transpose(2, 0, 1)[None, ...].astype(np.float32)

    input_name = session.get_inputs()[0].name
    scores = np.asarray(session.run(None, {input_name: tensor})[0]).reshape(-1)
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()

    order = np.argsort(-probabilities)[: max(1, int(top_k))]
    labels = _imagenet_labels()
    return [
        (
            labels[index] if 0 <= index < len(labels) else f"class {index}",
            float(probabilities[index]),
        )
        for index in order
    ]


def super_resolve(image, scale=2, model_path=None):
    """Upscale with FSRCNN x2 (needs opencv-contrib-python)."""
    if not hasattr(cv2, "dnn_superres"):
        raise ValueError(
            "super-resolution needs opencv-contrib-python "
            "(uninstall opencv-python first)"
        )
    if int(scale) != 2:
        raise ValueError("only scale=2 is supported (FSRCNN x2 model)")

    path = model_path or _download(FSRCNN_URL, _cache_path("FSRCNN_x2.pb"))
    upscaler = cv2.dnn_superres.DnnSuperResImpl_create()
    upscaler.readModel(path)
    upscaler.setModel("fsrcnn", 2)
    return upscaler.upsample(to_bgr(image))

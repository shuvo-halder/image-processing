"""Read frames from a video file."""

import os

import cv2


def probe(path):
    """Return basic video information: frame count, fps and frame size."""
    if not os.path.isfile(path):
        raise ValueError(f"video file not found: {path}")
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {path}")
        return {
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def iter_frames(path, every=1, max_frames=0):
    """Yield ``(frame_number, frame)`` for every ``every``-th frame.

    ``max_frames`` limits how many frames are yielded (0 = no limit).
    Frame numbers start at 1.
    """
    every = int(every)
    max_frames = int(max_frames)
    if every < 1:
        raise ValueError("every must be >= 1")
    if max_frames < 0:
        raise ValueError("max_frames must be >= 0")
    if not os.path.isfile(path):
        raise ValueError(f"video file not found: {path}")

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video: {path}")

    try:
        yielded = 0
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if (index - 1) % every != 0:
                continue
            yield index, frame
            yielded += 1
            if max_frames and yielded >= max_frames:
                break
    finally:
        capture.release()

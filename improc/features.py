"""Feature detection and matching: Hough, corners, template matching, ORB."""

import cv2
import numpy as np

from .basics import to_bgr, to_gray

MATCH_METHODS = {
    "ccoeff_normed": cv2.TM_CCOEFF_NORMED,
    "sqdiff_normed": cv2.TM_SQDIFF_NORMED,
    "ccorr_normed": cv2.TM_CCORR_NORMED,
}


def hough_lines(image, threshold=80, min_length=50, max_gap=10):
    """Detect straight line segments with the probabilistic Hough transform."""
    gray = to_gray(image)
    edge_map = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edge_map,
        1,
        np.pi / 180,
        int(threshold),
        minLineLength=int(min_length),
        maxLineGap=int(max_gap),
    )

    canvas = to_bgr(image).copy()
    if lines is not None:
        for line in lines[:, 0]:
            x1, y1, x2, y2 = (int(v) for v in line)
            cv2.line(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)
    return canvas


def hough_circles(
    image,
    dp=1.2,
    min_dist=30,
    param1=100,
    param2=30,
    min_radius=10,
    max_radius=100,
):
    """Detect circles with the Hough gradient method."""
    gray = cv2.medianBlur(to_gray(image), 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=max(1.0, float(dp)),
        minDist=int(min_dist),
        param1=int(param1),
        param2=int(param2),
        minRadius=int(min_radius),
        maxRadius=int(max_radius),
    )

    canvas = to_bgr(image).copy()
    if circles is not None:
        for x, y, radius in np.round(circles[0]).astype(int):
            cv2.circle(canvas, (x, y), radius, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), 2, (0, 0, 255), 3, cv2.LINE_AA)
    return canvas


def corners(image, max_corners=100, quality=0.01, min_distance=10):
    """Mark Shi-Tomasi corner points."""
    gray = to_gray(image)
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(max_corners),
        qualityLevel=float(quality),
        minDistance=int(min_distance),
    )

    canvas = to_bgr(image).copy()
    if points is not None:
        for x, y in points.reshape(-1, 2):
            cv2.circle(canvas, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)
    return canvas


def template_match(image, template, threshold=0.8, method="ccoeff_normed"):
    """Draw boxes around every place where ``template`` matches the image."""
    if method not in MATCH_METHODS:
        raise ValueError(
            f"invalid match method {method!r} (use {tuple(MATCH_METHODS)})"
        )

    if template.ndim == 2:
        base = to_gray(image)
        needle = to_gray(template)
    else:
        base = to_bgr(image)
        needle = to_bgr(template)

    height, width = needle.shape[:2]
    if height > base.shape[0] or width > base.shape[1]:
        raise ValueError("template is larger than the image")

    result = cv2.matchTemplate(base, needle, MATCH_METHODS[method])
    scores = result if method != "sqdiff_normed" else 1.0 - result

    ys, xs = np.where(scores >= float(threshold))
    candidates = sorted(
        ((float(scores[y, x]), int(x), int(y)) for y, x in zip(ys, xs)),
        reverse=True,
    )

    canvas = to_bgr(image).copy()
    accepted = []
    for _, x, y in candidates:
        if all(
            abs(x - ax) > width * 0.5 or abs(y - ay) > height * 0.5
            for ax, ay in accepted
        ):
            accepted.append((x, y))
            cv2.rectangle(
                canvas, (x, y), (x + width, y + height), (0, 255, 0), 2
            )
    return canvas


def match_features(image, other, max_features=500, ratio=0.75):
    """ORB feature matching between two images, drawn side by side."""
    base = to_bgr(image)
    second = to_bgr(other)

    orb = cv2.ORB_create(nfeatures=int(max_features))
    keypoints1, descriptors1 = orb.detectAndCompute(to_gray(base), None)
    keypoints2, descriptors2 = orb.detectAndCompute(to_gray(second), None)

    canvas = np.zeros(
        (max(base.shape[0], second.shape[0]), base.shape[1] + second.shape[1], 3),
        dtype=np.uint8,
    )
    canvas[: base.shape[0], : base.shape[1]] = base
    offset_x = base.shape[1]
    canvas[: second.shape[0], offset_x : offset_x + second.shape[1]] = second

    if (
        descriptors1 is None
        or descriptors2 is None
        or len(keypoints1) < 2
        or len(keypoints2) < 2
    ):
        return canvas

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(descriptors1, descriptors2, k=2)
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < float(ratio) * pair[1].distance
    ]

    for match in good[:80]:
        x1, y1 = keypoints1[match.queryIdx].pt
        x2, y2 = keypoints2[match.trainIdx].pt
        point1 = (int(x1), int(y1))
        point2 = (int(x2) + offset_x, int(y2))
        cv2.line(canvas, point1, point2, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, point1, 3, (0, 0, 255), -1)
        cv2.circle(canvas, point2, 3, (0, 0, 255), -1)
    return canvas

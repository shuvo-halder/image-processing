"""Panorama stitching with OpenCV's Stitcher."""

import cv2

STITCH_MODES = ("panorama", "scans")

_ERROR_REASONS = {
    cv2.Stitcher_ERR_NEED_MORE_IMGS: "need more overlapping images",
    cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "not enough overlap / homography failed",
    cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "camera parameter adjustment failed",
}


def stitch(images, mode="panorama"):
    """Stitch two or more overlapping images into one panorama."""
    if len(images) < 2:
        raise ValueError("stitch needs at least two images")
    if mode not in STITCH_MODES:
        raise ValueError(f"invalid stitch mode {mode!r} (use {STITCH_MODES})")
    if not hasattr(cv2, "Stitcher_create"):
        raise ValueError(
            "this OpenCV build has no Stitcher (install opencv-contrib-python)"
        )

    mode_flag = (
        cv2.Stitcher_PANORAMA if mode == "panorama" else cv2.Stitcher_SCANS
    )
    stitcher = cv2.Stitcher_create(mode_flag)
    status, panorama = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        reason = _ERROR_REASONS.get(status, f"status {status}")
        raise ValueError(f"stitching failed: {reason}")
    return panorama

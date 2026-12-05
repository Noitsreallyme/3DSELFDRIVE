"""Heuristic traffic-light state guesser (HSV), used only to pre-label.

COCO detectors box a traffic light but don't say its color. This guesses
red / yellow / green / off from the lit pixels inside the box so that in CVAT
you mostly confirm instead of retyping. The trained detector replaces this.
"""
from __future__ import annotations

import cv2
import numpy as np

# OpenCV hue is 0..179.
_RANGES = {
    "tl_red": [((0, 90, 150), (10, 255, 255)), ((165, 90, 150), (179, 255, 255))],
    "tl_yellow": [((11, 90, 150), (34, 255, 255))],
    "tl_green": [((35, 60, 140), (100, 255, 255))],  # wide: LED greens skew cyan
}


def guess_state(bgr_crop: np.ndarray, min_frac: float = 0.02) -> str:
    """Return tl_red / tl_yellow / tl_green / tl_off for a BGR crop of one light."""
    if bgr_crop is None or bgr_crop.size == 0 or min(bgr_crop.shape[:2]) < 4:
        return "tl_off"
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    n = hsv.shape[0] * hsv.shape[1]
    scores = {}
    for state, ranges in _RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        scores[state] = cv2.countNonZero(mask) / n
    best = max(scores, key=scores.get)
    return best if scores[best] >= min_frac else "tl_off"

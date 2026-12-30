"""Boxes drawn on photos."""
from __future__ import annotations

import cv2
import numpy as np

from .data import Box

FOUND, FALSE, MISSED = (70, 225, 255), (230, 60, 255), (255, 255, 255)     # yellow, pink, white (BGR)


def _segments(b: Box, dashed: bool, dash: float = 11, gap: float = 8):
    corners = [(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)]
    for (xa, ya), (xb, yb) in zip(corners, corners[1:] + corners[:1]):
        length = max(1e-6, abs(xb - xa) + abs(yb - ya))
        n = max(1, round((length + gap) / (dash + gap))) if dashed else 1
        part = 1 if not dashed else dash / (dash + gap)
        for i in range(n):
            t0, t1 = i / n, (i + part) / n
            yield (xa + (xb - xa) * t0, ya + (yb - ya) * t0), (xa + (xb - xa) * t1, ya + (yb - ya) * t1)


def box(img: np.ndarray, b: Box, colour, dashed: bool = False, thick: int = 3) -> None:
    """A coloured line on a dark one: it stays visible on a white roof as well as on a black one."""
    for shade, width in (((20, 20, 20), thick + 2), (colour, thick)):
        for p, q in _segments(b, dashed):
            cv2.line(img, tuple(round(v) for v in p), tuple(round(v) for v in q), shade, width, cv2.LINE_AA)


def picture(photo: np.ndarray, found=(), false=(), missed=(), side: int = 1024) -> np.ndarray:
    """The photo with its boxes: found in yellow, false alarms in pink, missed objects in white dashes."""
    k = max(1.0, side / max(photo.shape[:2]))
    out = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else photo.copy()
    for boxes, colour, dashed in ((missed, MISSED, True), (false, FALSE, False), (found, FOUND, False)):
        for b in boxes:
            box(out, Box(b.x1 * k, b.y1 * k, b.x2 * k, b.y2 * k), colour, dashed)
    return out

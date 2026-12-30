#!/usr/bin/env python3
"""The floor: what a colour threshold finds in the pools, without any AI. A model that does worse brings nothing.

    python tools/blue_filter.py

This is the filter that suggested pools to label in v1. Its boxes are in results/pool/half-a_blue-filter_none.jsonl.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aerial.classes import CLASSES  # noqa: E402
from aerial.data import Box  # noqa: E402
from aerial.exams import Exam, Run  # noqa: E402

METRES = 0.2165                      # one pixel of the photos of Cannes


def blue_spots(photo: np.ndarray) -> list[Box]:
    """Bright blue spots of 8 to 200 square metres that fill their box. The largest first, 12 at most."""
    blue, _, red = (photo[:, :, i].astype(np.int16) for i in range(3))
    hue, saturation, value = (cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)[:, :, i] for i in range(3))
    water = (hue >= 85) & (hue <= 112) & (saturation >= 70) & (value >= 110) & (blue - red >= 45)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    water = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, disc)
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, disc)
    spots = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(water, connectivity=8)[2][1:]:
        if 8 <= area * METRES ** 2 <= 200 and max(w, h) <= 3 * min(w, h) and area >= .55 * w * h:
            spots.append((area, Box(float(x), float(y), float(x + w), float(y + h))))
    return [b for _, b in sorted(spots, key=lambda s: -s[0])[:12]]


def main() -> None:
    exam = Exam(CLASSES["pool"].folder, "a")
    with tempfile.TemporaryDirectory() as tmp:
        run = Run.start(Path(tmp), {"class": "pool", "half": "a", "model": "blue-filter", "examples": "none"})
        for name in exam.photos:
            run.add({"photo": name, "boxes": [b.corners(3) for b in blue_spots(exam.data.photo(name))]})
        for photos in (exam.short, exam.photos):
            s = run.summary(exam, photos)
            print(f"{s['photos']} photos: F1 {s['f1']:.2f}, {s['found']} found, {s['missed']} missed, "
                  f"{s['false']} false alarms")


if __name__ == "__main__":
    main()

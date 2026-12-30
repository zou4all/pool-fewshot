"""Large photos. They are cut in pieces close to the size of the test photos, because an object must keep the
size that the detectors were tested with. Then the answers are put back together."""
from __future__ import annotations

import numpy as np

from .data import Box, shared

SIDE = 512            # side of a piece, in pixels
MARGIN = 64           # what two neighbours have in common


def pieces(photo: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """[(x, y of its corner, piece), ...]. A photo up to 640 pixels stays whole."""
    def cuts(length: int) -> list[tuple[int, int]]:
        if length <= 1.25 * SIDE:
            return [(0, length)]
        n = int(np.ceil((length - MARGIN) / (SIDE - MARGIN)))
        starts = [round(i * (length - SIDE) / (n - 1)) for i in range(n)]
        return [(s, s + SIDE) for s in starts]

    return [(x0, y0, photo[y0:y1, x0:x1]) for y0, y1 in cuts(photo.shape[0]) for x0, x1 in cuts(photo.shape[1])]


def once(boxes: list[Box]) -> list[Box]:
    """An object seen on two pieces counts once: the larger box is kept."""
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.area):
        if not any(shared(b, k) > 0.6 * min(b.area, k.area) for k in kept):
            kept.append(b)
    return kept

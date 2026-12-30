"""Scoring, the same for both methods."""
from __future__ import annotations

import numpy as np

from .data import Box, iou, shared

IOU = 0.3             # a box counts from this overlap with a label


def match(found: list[Box], truth: list[Box], ignore=(), edge=None) -> tuple[list[str], list[int]]:
    """Every box takes the best label still free. -> (verdict on each box, labels nobody found)

    "found", "false" (alarm), or "ignored": it counts neither for nor against. That happens on half a
    only, on the spots set aside when the labels were checked by eye, and for a small false alarm
    stuck to the edge of the photo (edge = width, height, area), where labels are not reliable."""
    free, verdicts = set(range(len(truth))), []
    for b in found:
        best, i = max(((iou(b, truth[i]), i) for i in free), default=(0.0, -1))
        if best >= IOU:
            free.discard(i)
            verdicts.append("found")
            continue
        aside = any(_inside(b, z) >= 0.5 for z in ignore)
        verdicts.append("ignored" if aside else "false")
    missed = sorted(free)
    if edge:
        w, h, area = edge
        for k, b in enumerate(found):
            at_edge = min(b.x1, b.y1) <= 3 or b.x2 >= w - 3 or b.y2 >= h - 3
            if verdicts[k] == "false" and at_edge and b.area <= area \
                    and not any(_inside(b, truth[i]) >= 0.5 for i in missed):
                verdicts[k] = "ignored"
    return verdicts, missed


def _inside(a: Box, b: Box) -> float:
    """Share of the smaller box covered by the other one."""
    return shared(a, b) / max(1e-9, min(a.area, b.area))


def f1(found, false, missed):
    """One number for finding objects without false alarms: 1 is perfect."""
    return 2 * found / np.maximum(2 * found + false + missed, 1e-9)


def summary(rows: list[tuple[int, int, int]], draws: int = 4000) -> dict:
    """rows = (found, false alarms, missed) of every photo. The 95 % interval comes from drawing the
    photos again at random, with repeats (bootstrap)."""
    a = np.array(rows, float).reshape(-1, 3)
    found, false, missed = a.sum(0)
    again = np.random.default_rng(1).multinomial(len(a), np.full(len(a), 1 / len(a)), size=draws) @ a
    low, high = np.quantile(f1(*again.T), (.025, .975))
    return {"photos": len(a), "found": int(found), "false": int(false), "missed": int(missed),
            "precision": found / max(1, found + false), "recall": found / max(1, found + missed),
            "f1": float(f1(found, false, missed)), "low": float(low), "high": float(high)}


def gain(before: list[tuple[int, int, int]], after: list[tuple[int, int, int]], draws: int = 4000) -> tuple:
    """How much F1 changes between two tests of the same photos -> (change, low, high). For the 95 % interval, both
    tests are drawn again together."""
    a, b = (np.array(rows, float).reshape(-1, 3) for rows in (before, after))
    again = np.random.default_rng(1).multinomial(len(a), np.full(len(a), 1 / len(a)), size=draws)
    low, high = np.quantile(f1(*(again @ b).T) - f1(*(again @ a).T), (.025, .975))
    return float(f1(*b.sum(0)) - f1(*a.sum(0))), float(low), float(high)


def average_precision(photos: list[tuple[list, list[Box]]], threshold: float = IOU) -> float:
    """AP over the whole set: every box of every photo ranked together by its score.

    photos = (boxes found as (box, score), labels). A photo without object weighs through its false
    alarms. No score threshold is involved."""
    objects = sum(len(truth) for _, truth in photos)
    ranked = sorted(((float(s), i, b) for i, (found, _) in enumerate(photos) for b, s in found),
                    key=lambda t: -t[0])
    if not objects or not ranked:
        return 0.0
    free = [set(range(len(truth))) for _, truth in photos]
    hit = np.zeros(len(ranked))
    for k, (_, i, b) in enumerate(ranked):
        best, j = max(((iou(b, photos[i][1][j]), j) for j in free[i]), default=(0.0, -1))
        if best >= threshold:
            free[i].discard(j)
            hit[k] = 1
    recall = np.cumsum(hit) / objects
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(precision * np.diff(recall, prepend=0.0)))

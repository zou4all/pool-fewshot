"""The examples of the few-shot detector: the ones that were picked, or others drawn at random on half a."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

from .data import Box, Dataset, iou, place_of, size_of


def crops(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.jpg"))


def picked(data: Dataset) -> list[tuple[str, Box]]:
    """The five examples, on their photos: [(photo, box), ...]. "03_solar-ABC__1.jpg" was cut from label 1 of the
    photo "solar-ABC". Pools have a separate set for the linear classifier."""
    files = crops(data.folder / "examples_linear") or crops(data.folder / "examples")
    names = [re.fullmatch(r"\d+_(.+)__(\d+)", f.stem) for f in files]
    return [(m[1], data.labels(m[1])[int(m[2])]) for m in names if m]


# ------------------------------------------------------------------ drawn at random

def candidates(data: Dataset) -> list[tuple[str, Box]]:
    """Objects of half a that make a good example: whole, of an ordinary size, and counted once even if
    two overlapping photos show them."""
    whole = []
    for name in data.half("a"):
        w, h = size_of(data.path(name))
        whole += [(name, b) for b in data.labels(name) if b.x1 >= 1 and b.y1 >= 1 and b.x2 <= w - 1 and b.y2 <= h - 1]
    sizes = sorted(b.area ** .5 for _, b in whole)
    usual = sizes[len(sizes) // 2]
    out, seen = [], defaultdict(list)
    for name, b in whole:
        if not usual / 3 <= b.area ** .5 <= usual * 3:
            continue
        x, y = (int(v) for v in name.rsplit("_", 2)[1:]) if place_of(name) != name else (0, 0)
        here = Box(b.x1 + x, b.y1 + y, b.x2 + x, b.y2 + y)               # on the map of the place
        if not any(iou(here, k) > .5 for k in seen[place_of(name)]):
            seen[place_of(name)].append(here)
            out.append((name, b))
    return out


def draw_examples(data: Dataset, n: int, draw: int = 0) -> list[tuple[str, Box]]:
    """One object per place in turn, places and objects in random order, so that the examples do not all come from
    the same spot. The first 5 are part of the first 10, and so on."""
    rng, places = random.Random(draw), defaultdict(list)
    for name, b in candidates(data):
        places[place_of(name)].append((name, b))
    order = sorted(places)
    rng.shuffle(order)
    for place in order:
        rng.shuffle(places[place])
    out = []
    while len(out) < n and any(places.values()):
        out += [places[place].pop() for place in order if places[place]]
    return out[:n]

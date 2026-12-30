"""Boxes, labels, photos, and the two halves of a dataset."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Box:
    """In pixels, from the top left corner of the photo."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.w * self.h

    def clip(self, w: float, h: float) -> "Box":
        return Box(max(0, self.x1), max(0, self.y1), min(w, self.x2), min(h, self.y2))

    def move(self, dx: float, dy: float) -> "Box":
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def corners(self, digits: int = 1) -> list[float]:
        return [round(v, digits) for v in (self.x1, self.y1, self.x2, self.y2)]


def shared(a: Box, b: Box) -> float:
    """Area common to two boxes."""
    return max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))


def iou(a: Box, b: Box) -> float:
    """Overlap of two boxes: common area over total area, from 0 to 1."""
    inter = shared(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------------ photos and labels

def read_photo(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read this photo: {path}")
    return img


@cache
def size_of(path: Path) -> tuple[int, int]:
    h, w = read_photo(path).shape[:2]
    return w, h


def read_labels(path: Path, w: int, h: int) -> list[Box]:
    """YOLO labels, one object per line: class, centre x, centre y, width, height, as shares of the
    photo. No file means no object."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        if len(line.split()) < 5:
            continue
        x, y, bw, bh = (float(v) for v in line.split()[1:5])
        out.append(Box((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def write_labels(path: Path, boxes: list[Box], w: int, h: int) -> None:
    path.write_text("\n".join(f"0 {(b.x1 + b.x2) / 2 / w:.6f} {(b.y1 + b.y2) / 2 / h:.6f} "
                              f"{b.w / w:.6f} {b.h / h:.6f}" for b in boxes))


# ------------------------------------------------------------------ the two halves

def place_of(name: str) -> str:
    """The place a photo comes from. "golf-03_t_448_896" is a piece of "golf-03_t", cut at x 448 and
    y 896. A photo whose name does not end with two numbers is a place of its own."""
    parts = name.rsplit("_", 2)
    return parts[0] if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() else name


def half(names: list[str], which: str) -> list[str]:
    """Half "a", to choose every setting, or half "b", the final exam.

    Places are sorted, then dealt out in turn. All the photos of a place go to the same half: they
    overlap, so the same object could otherwise be on both sides."""
    places = sorted({place_of(n) for n in names})
    keep = set(places[0 if which == "a" else 1::2])
    return [n for n in names if place_of(n) in keep]


class Dataset:
    """data/<class>: tiles/, the photos, and labels/, one text file per photo that holds an object."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.names = [f.stem for f in sorted((self.folder / "tiles").glob("*.jpg"))]
        if not self.names:
            raise SystemExit(f"No photo in {self.folder / 'tiles'}")

    def path(self, name: str) -> Path:
        return self.folder / "tiles" / f"{name}.jpg"

    def photo(self, name: str) -> np.ndarray:
        return read_photo(self.path(name))

    def labels(self, name: str) -> list[Box]:
        return read_labels(self.folder / "labels" / f"{name}.txt", *size_of(self.path(name)))

    def half(self, which: str) -> list[str]:
        return half(self.names, which)

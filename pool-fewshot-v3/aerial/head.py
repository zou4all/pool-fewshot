"""A linear classifier on the frozen vectors of DINOv3.

The prototype compares: it cannot learn which direction separates a solar panel from a glass roof. A
ridge regression on the same vectors can, in a few seconds, from five examples:

  positives   the squares in the middle of the five objects, read on their own photo, in 8 orientations
  negatives   squares of photos of half a that hold no object, then the ones that this classifier
              still takes for an object
  strength    of the regularisation: chosen by leaving out one example at a time

Only half a is read. A third of its empty photos is not used at all, so that a score threshold can be
chosen on photos that the classifier has never seen."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .data import Box, Dataset
from .dinov3 import Scale

STRENGTHS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


@dataclass
class LinearHead:
    weights: np.ndarray
    bias: float
    strength: float
    seen: set                    # photos it learnt from

    def maps(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (map that places the boxes, map that scores them, from 0 to 1)"""
        s = (grid.reshape(-1, grid.shape[-1]) @ self.weights + self.bias).reshape(grid.shape[:2])
        return s, 1.0 / (1.0 + np.exp(-2.0 * s))


def views(img: np.ndarray, b: Box):
    """The photo in 8 orientations, with the box in its new place."""
    for _ in range(4):
        w = img.shape[1]
        yield img, b
        yield np.ascontiguousarray(img[:, ::-1]), Box(w - b.x2, b.y1, w - b.x1, b.y2)
        img, b = np.ascontiguousarray(np.rot90(img)), Box(b.y1, w - b.x2, b.y2, w - b.x1)


def middle(grid: np.ndarray, img: np.ndarray, b: Box, share: float = 0.6) -> np.ndarray:
    """Vectors of the squares in the middle of a box: its corners are mostly background."""
    def inside(lo: float, hi: float, n: int, length: int) -> np.ndarray:
        cut, step = (1.0 - share) / 2.0 * (hi - lo), length / n
        centres = (np.arange(n) + 0.5) * step
        i = np.nonzero((centres >= lo + cut) & (centres <= hi - cut))[0]
        return i if len(i) else np.array([min(n - 1, int((lo + hi) / 2 / step))])

    rows = inside(b.y1, b.y2, grid.shape[0], img.shape[0])
    cols = inside(b.x1, b.x2, grid.shape[1], img.shape[1])
    return grid[np.ix_(rows, cols)].reshape(-1, grid.shape[-1])


def ridge(yes: np.ndarray, no: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
    """Yes = +1, no = -1, both with the same total weight. Solved directly: nothing to converge."""
    x = np.concatenate([yes, no])
    y = np.concatenate([np.ones(len(yes)), -np.ones(len(no))]).astype(np.float32)
    share = np.concatenate([np.full(len(yes), 0.5 / len(yes)), np.full(len(no), 0.5 / len(no))])
    share = share / share.sum()
    mean, level = share @ x, float(share @ y)
    x = x - mean
    left = (x * share[:, None]).T.astype(np.float64)
    a = left @ x
    a[np.diag_indices_from(a)] += strength
    w = np.linalg.solve(a, left @ (y - level)).astype(np.float32)
    return w, float(level - mean @ w)


def choose_strength(yes, example, no, photo) -> float:
    """Learn without one example, look for it among the squares of photos left out too."""
    groups, best = sorted(set(example)), {}
    if len(groups) < 2:
        return 1e-2
    for strength in STRENGTHS:
        scores = []
        for k, g in enumerate(groups):
            out = photo % len(groups) == k
            if not out.any() or out.all():
                continue
            w, b = ridge(yes[example != g], no[~out], strength)
            s = np.concatenate([yes[example == g], no[out]]) @ w + b
            hit = np.argsort(-s, kind="stable") < (example == g).sum()
            scores.append(float((np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit].mean()))
        best[strength] = float(np.mean(scores)) if scores else 0.0
    return max(s for s, v in best.items() if v >= max(best.values()) - 1e-9)     # a tie: the strongest


def learn(encoder, data: Dataset, examples: list[tuple[str, Box]], scale: Scale, seed: int = 0,
          photos: int = 120, squares: int = 150, hard: int = 20) -> LinearHead:
    """examples = [(photo of half a, box of the object), ...]"""
    def grid(img: np.ndarray) -> np.ndarray:
        return encoder.grid(img, scale.size(img, encoder.patch))

    yes, example = [], []
    for i, (name, b) in enumerate(examples):
        for img, box in views(data.photo(name), b):
            yes.append(middle(grid(img), img, box))
            example += [i] * len(yes[-1])
    yes, example = np.concatenate(yes).astype(np.float32), np.array(example)

    empty = [n for n in data.half("a") if not data.labels(n)]
    random.Random(seed).shuffle(empty)
    aside = round(len(empty) / 3)
    empty = empty[aside:aside + photos]
    if not empty:
        raise SystemExit("The linear head needs photos of half a without any object.")

    rng, no, photo = np.random.default_rng(seed), [], []
    for i, name in enumerate(empty):
        g = grid(data.photo(name)).reshape(-1, yes.shape[1])
        no.append(g[rng.choice(len(g), size=min(squares, len(g)), replace=False)])
        photo += [i] * len(no[-1])
    w, b = ridge(yes, np.concatenate(no).astype(np.float32), 1e-2)
    for i, name in enumerate(empty):                 # what this first try still takes for an object
        g = grid(data.photo(name)).reshape(-1, yes.shape[1])
        no.append(g[np.argsort(-(g @ w + b))[:hard]])
        photo += [i] * len(no[-1])
    no, photo = np.concatenate(no).astype(np.float32), np.array(photo)

    strength = choose_strength(yes, example, no, photo)
    w, b = ridge(yes, no, strength)
    return LinearHead(w, b, strength, set(empty) | {name for name, _ in examples})

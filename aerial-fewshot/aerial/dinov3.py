"""The few-shot detector: five examples, a frozen DINOv3, nothing trained in the network.

A photo goes through the network once and comes out as a grid of small squares, 16 x 16 pixels each,
with one vector per square. Every square gets a score, and every peak of the scores becomes a box.

Two ways to score a square:

  prototype   how much it looks like the five examples, minus how much it looks like known false
              alarms. This is the recipe of pool-fewshot v2.
  linear      a linear classifier learnt in a few seconds on the same vectors (head.py)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .classes import Class
from .data import Box, iou
from .ign import resolution

MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
MAX_SIDE = 1040          # largest photo given to the network, in pixels


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


# ------------------------------------------------------------------ from a photo to vectors

class DINOv3:
    """The frozen network. Its weights are free, but the licence has to be accepted on Hugging Face."""

    def __init__(self, name: str = MODEL) -> None:
        try:
            import torch
            from transformers import AutoModel
        except ImportError as e:
            raise SystemExit(f"{e.name} is missing: pip install -r requirements-dinov3.txt") from None
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.net = AutoModel.from_pretrained(name).to(self.device).eval()
        except OSError:
            raise SystemExit(f"Cannot load {name}. Accept its licence on https://huggingface.co/{name}, "
                             "then run: hf auth login") from None
        if self.device == "cuda":
            self.net = self.net.half()
        self.patch = self.net.config.patch_size
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)

    def grid(self, img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """The photo resized to (height, width) -> (rows, columns, numbers per square)"""
        torch, (h, w) = self.torch, size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[0] > h else cv2.INTER_LINEAR)
        with torch.inference_mode():
            t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(self.device).permute(2, 0, 1)[None]
            t = (t.float().div_(255.0) - self.mean) / self.std
            out = self.net(pixel_values=t.to(self.net.dtype)).last_hidden_state[0]
            if not torch.isfinite(out).all():            # a few networks overflow in half precision
                self.net = self.net.float()
                out = self.net(pixel_values=t).last_hidden_state[0]
        rows, cols = h // self.patch, w // self.patch
        squares = out[len(out) - rows * cols:]          # the first vectors describe the whole photo
        return unit(squares.float().cpu().numpy().reshape(rows, cols, -1))


class RawPixels:
    """No network: a square is described by its 4 x 4 average colours. For the tests, and to see what
    colour alone can do."""
    patch = 14

    def grid(self, img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        rows, cols = size[0] // self.patch, size[1] // self.patch
        small = cv2.resize(img, (cols * 4, rows * 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return unit(small.reshape(rows, 4, cols, 4, 3).transpose(0, 2, 1, 3, 4).reshape(rows, cols, -1))


# ------------------------------------------------------------------ settings of a class

@dataclass
class Scale:
    """How much a photo is enlarged, so that an object covers the same number of squares everywhere."""
    object_px: float     # size of the object on the photos
    squares: int = 4     # squares that it should cover
    window: int = 0      # squares around a peak where there is no other object; 0 = one object

    @classmethod
    def of(cls, c: Class) -> "Scale":
        d = c.dinov3
        if not d:
            raise SystemExit(f'Add the size of a {c.one} to classes.json: "dinov3": {{"object_m": 6, "lat": 43.5}}')
        return cls(d["object_m"] / resolution(d["lat"]), d.get("squares", 4), d.get("window", 0))

    def size(self, img: np.ndarray, patch: int) -> tuple[int, int]:
        """(height, width) given to the network."""
        def fit(v: float) -> int:
            return max(2 * patch, int(round(v / patch)) * patch)

        k = self.squares * patch / max(4.0, self.object_px)
        h, w = fit(int(img.shape[0] * k)), fit(int(img.shape[1] * k))
        if max(h, w) > MAX_SIDE:
            f = MAX_SIDE / max(h, w)
            h, w = fit(int(h * f)), fit(int(w * f))
        return h, w


# ------------------------------------------------------------------ scoring the squares

def bank(encoder, crops: list[np.ndarray], squares: int, turns: int = 4) -> np.ndarray:
    """One vector per view of each crop. From above an object has no right way up: every crop is turned
    and mirrored."""
    side, out = squares * encoder.patch, []
    for crop in crops:
        h, w = crop.shape[:2]
        for k in range(turns):
            turn = cv2.getRotationMatrix2D((w / 2, h / 2), 360.0 * k / turns, 1.0)
            view = cv2.warpAffine(crop, turn, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            for v in (view, cv2.flip(view, 1)):
                g = encoder.grid(v, (side, side))
                out.append(g.reshape(-1, g.shape[-1]).mean(axis=0))
    return unit(np.stack(out))


class Prototype:
    """Likeness to the examples, minus likeness to the crops that fooled the detector on photos known to
    hold no object."""

    def __init__(self, encoder, examples: list[np.ndarray], false_alarms: list[np.ndarray],
                 scale: Scale, weight: float = 0.35) -> None:
        self.yes, self.weight = bank(encoder, examples, scale.squares), weight
        self.no = bank(encoder, false_alarms, scale.squares, turns=1) if false_alarms else None

    def _score(self, squares, yes, no) -> np.ndarray:
        s = (squares @ yes.T).mean(axis=1)
        return s if no is None else s - self.weight * (squares @ no.T).max(axis=1)

    def maps(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (map that places the boxes, map that scores them). The first one is compared with the photo's
        own background, which makes objects stand out; the second one can be compared between photos."""
        flat = grid.reshape(-1, grid.shape[-1])
        mean = flat.mean(axis=0, keepdims=True)
        no = None if self.no is None else unit(self.no - mean)
        place = self._score(unit(flat - mean), unit(self.yes - mean), no)
        return place.reshape(grid.shape[:2]), self._score(flat, self.yes, self.no).reshape(grid.shape[:2])


# ------------------------------------------------------------------ from scores to boxes

def boxes_at_peaks(place: np.ndarray, score: np.ndarray, size: tuple[int, int], scale: Scale,
                   floor_share: float = 90, down: float = 0.4, at_least: int = 3, most: int = 30,
                   margin: float = 0.08) -> list[tuple[Box, float]]:
    """Every peak above the floor (the 90 % lowest squares) is an object. Its box grows from the peak over
    the squares that keep 40 % of its height. Best score first."""
    rows, cols = place.shape
    h, w = size
    sy, sx = h / rows, w / cols
    window = scale.window or max(3, scale.squares | 1)
    top = cv2.dilate(place.astype(np.float32), np.ones((window, window), np.uint8))
    floor = float(np.percentile(place, floor_share))
    ys, xs = np.where((place >= top - 1e-9) & (place >= floor))
    out: list[tuple[Box, float]] = []
    for i in np.argsort([-score[y, x] for y, x in zip(ys, xs)]):
        y, x = int(ys[i]), int(xs[i])
        y0, y1, x0, x1, n = _grow(place, y, x, floor + down * (place[y, x] - floor),
                                  max(4, (scale.squares * 3) ** 2))
        if n < at_least:
            continue                                 # a spike, not an object
        b = Box(x0 * sx, y0 * sy, (x1 + 1) * sx, (y1 + 1) * sy)
        mx, my = (b.x2 - b.x1) * margin, (b.y2 - b.y1) * margin
        b = Box(b.x1 - mx, b.y1 - my, b.x2 + mx, b.y2 + my).clip(float(w), float(h))
        if all(iou(b, k) <= 0.35 for k, _ in out):
            out.append((b, float(score[y, x])))
        if len(out) >= most:
            break
    return out


def _grow(place: np.ndarray, y: int, x: int, floor: float, limit: int) -> tuple[int, int, int, int, int]:
    """Squares connected to a peak and above a floor. -> (first and last row, first and last column, count)"""
    rows, cols = place.shape
    seen, todo = {(y, x)}, deque([(y, x)])
    y0 = y1 = y
    x0 = x1 = x
    while todo and len(seen) <= limit:
        cy, cx = todo.popleft()
        y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
        for p in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
            if 0 <= p[0] < rows and 0 <= p[1] < cols and p not in seen and place[p] >= floor:
                seen.add(p)
                todo.append(p)
    return y0, y1, x0, x1, len(seen)

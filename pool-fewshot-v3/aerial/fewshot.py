"""The few-shot detector of a class, ready to use."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .classes import Class
from .data import Box, Dataset, read_photo
from .dinov3 import DINOv3, Prototype, Scale, boxes_at_peaks
from .examples import crops, draw_examples, picked
from .head import LinearHead, learn
from .pieces import once, pieces


@dataclass
class FewShot:
    encoder: object                      # what turns a photo into vectors: DINOv3
    scorer: Prototype | LinearHead       # what gives a score to each vector
    scale: Scale
    threshold: float | None              # chosen on half a; None: no threshold for this setting
    method: str
    examples: int

    @classmethod
    def of(cls, c: Class, method: str = "", encoder=None, random: int = 0, draw: int = 0) -> "FewShot":
        """method: "prototype" or "linear"; by default, the one of the final table. random: learn from this many
        examples drawn at random, instead of the five that were picked."""
        method = "linear" if random else method or c.dinov3.get("method", "linear")
        data, scale, encoder = Dataset(c.folder), Scale.of(c), encoder or DINOv3()
        threshold = None if random else c.dinov3.get("threshold", {}).get(method)
        if method == "prototype":
            yes, no = ([read_photo(f) for f in crops(c.folder / folder)] for folder in ("examples", "false_alarms"))
            return cls(encoder, Prototype(encoder, yes, no, scale), scale, threshold, method, len(yes))
        examples = draw_examples(data, random, draw) if random else picked(data)
        return cls(encoder, learn(encoder, data, examples, scale), scale, threshold, method, len(examples))

    def look(self, photo: np.ndarray) -> tuple[list[tuple[Box, float]], np.ndarray]:
        """-> (every box with its score, best first; map of the scores, one per square of the photo)"""
        place, score = self.scorer.maps(self.encoder.grid(photo, self.scale.size(photo, self.encoder.patch)))
        return boxes_at_peaks(place, score, photo.shape[:2], self.scale), place

    def search(self, photo: np.ndarray) -> tuple[list[Box], np.ndarray | None]:
        """The boxes above the threshold, on a photo of any size. The map is given if the photo is in one piece."""
        found, cuts, place = [], pieces(photo), None
        for x, y, piece in cuts:
            boxes, place = self.look(piece)
            found += [b.move(x, y) for b, score in boxes if self.threshold is None or score >= self.threshold]
        return (once(found), None) if len(cuts) > 1 else (found, place)

"""The classes of objects described in classes.json."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Class:
    key: str               # its folder under data/
    title: str
    one: str               # the words of the question
    many: str
    hint: str              # what one box is, the way the labels of this class were drawn
    words: tuple           # an answer is kept when its label holds one of these words
    dinov3: dict = field(default_factory=dict)      # for dino.py: size in metres, thresholds chosen on half a

    @property
    def folder(self) -> Path:
        return ROOT / "data" / self.key


CLASSES = {k: Class(key=k, **{**d, "words": tuple(d["words"])})
           for k, d in json.loads((ROOT / "classes.json").read_text(encoding="utf-8")).items()}

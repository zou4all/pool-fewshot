"""The generative models that were tested, described in models.json."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .classes import ROOT


@dataclass(frozen=True)
class Model:
    """Every family writes a box its own way. A model that reads the photo well still scores zero when its numbers
    are read in the wrong order."""
    tag: str                    # its name in Ollama
    name: str
    gb: float = 0               # size of the download
    box: str = "bbox_2d"        # the word asked for: bbox_2d like Qwen, box_2d like Gemma
    order: str = "xyxy"         # the numbers that come back: x first, or y first
    unit: str = "1000"          # they go from 0 to 1000, from 0 to "1", or they are pixels ("px") of the picture sent

    def edges(self, w: int, h: int) -> tuple[float, float]:
        """The numbers of the right edge and of the bottom edge of a picture."""
        return {"1000": (1000, 1000), "1": (1, 1), "px": (w, h)}[self.unit]


MODELS = {tag: Model(tag, **about)
          for tag, about in json.loads((ROOT / "models.json").read_text(encoding="utf-8")).items()}


def model(tag: str) -> Model:
    """A model that is not in the list is asked like Qwen3-VL."""
    return MODELS.get(tag) or Model(tag, tag)

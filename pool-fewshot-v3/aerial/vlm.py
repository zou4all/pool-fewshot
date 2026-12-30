"""Ask a generative vision-language model where the objects are.

A photo and a question go in, text comes out: a JSON list of boxes, with numbers from 0 to 1000.
There is no training and no threshold. Four ways to ask:

  none       the question alone
  dialogue   four solved photos first, each followed by its right answer, then the new photo
  glued      five example objects in a band glued on top of the photo, in one single picture
  separate   the same five examples in a picture of their own, sent before the photo
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import cv2
import numpy as np

from .classes import Class
from .data import Box, iou, read_photo
from .models import Model, model
from .ollama import Ollama
from .pieces import once, pieces

MODEL = "qwen3-vl:4b-instruct"           # the one that took the final exam
WAYS = ("none", "dialogue", "glued", "separate")
SIDE = 1024           # a photo is enlarged to this size: a pool is only ~40 px wide on a 512 px photo


# ------------------------------------------------------------------ the question

def question(c: Class, way: str = "none", m: Model = model(MODEL)) -> str:
    numbers = "[x1, y1, x2, y2]" if m.box == "bbox_2d" else "[y1, x1, y2, x2]"

    def form(picture: str) -> str:
        return (f'Answer with a JSON list only, one entry per {c.one}, like '
                f'[{{"{m.box}": {numbers}, "label": "{c.one}"}}]. '
                f'Coordinates are integers from 0 to 1000, relative to the width and height of the {picture}. ')

    if way == "glued":
        return (f"The band at the top of this image shows 5 examples of {c.many} seen from above, each "
                "inside a red rectangle. Below the black line is an aerial photo, also taken from "
                f"directly above. Find every {c.one} in the photo below the line, not in the band. {c.hint} "
                + form("whole image") + f"If there is no {c.one} in the photo, answer [].")
    if way == "separate":
        return (f"The first image shows 5 examples of {c.many} seen from above, each inside a red rectangle. "
                "The second image is the aerial photo to search, also taken from directly above. "
                f"Find every {c.one} in the second image. {c.hint} "
                + form("second image") + f"If there is no {c.one}, answer [].")
    return (f"This is an aerial photo taken from directly above. Find every {c.one}. {c.hint} "
            + form("photo") + f"If there is no {c.one}, answer [].")


def right_answer(c: Class, boxes: list[Box], w: int, h: int, m: Model = model(MODEL)) -> str:
    """The answer of a solved photo, written the way the model writes its own."""
    k, digits, out = SIDE / max(w, h), 3 if m.unit == "1" else None, []
    right, bottom = m.edges(round(w * k), round(h * k))              # of the photo as it is sent, enlarged
    kx, ky = right / w, bottom / h
    for b in boxes:
        x1, y1, x2, y2 = (round(v, digits) for v in (b.x1 * kx, b.y1 * ky, b.x2 * kx, b.y2 * ky))
        out.append({m.box: [y1, x1, y2, x2] if m.order == "yxyx" else [x1, y1, x2, y2], "label": c.one})
    return json.dumps(out)


# ------------------------------------------------------------------ the examples, all from half a

def _examples(c: Class, kind: str) -> list[dict]:
    path = c.folder / "exam_a.json"
    if not path.exists():
        raise SystemExit(f"There is no solved example for this object: {path} is missing.")
    return json.loads(path.read_text())[kind]


def solved_photos(c: Class) -> list[tuple[np.ndarray, list[Box]]]:
    """The four photos of the dialogue, with their right boxes. One of them holds no object."""
    out = []
    for e in _examples(c, "dialogue"):
        photo = read_photo(c.folder / "tiles" / f"{e['photo']}.jpg")
        x0, y0, x1, y1 = e.get("part") or (0, 0, photo.shape[1], photo.shape[0])
        out.append((photo[y0:y1, x0:x1], [Box(*b) for b in e["boxes"]]))
    return out


def five_objects(c: Class) -> list[tuple[np.ndarray, Box]]:
    """The five objects of the band, and of the separate picture, on their photos."""
    return [(read_photo(c.folder / "tiles" / f"{e['photo']}.jpg"), Box(*e["box"])) for e in _examples(c, "glued")]


# ------------------------------------------------------------------ the pictures

def jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def enlarge(img: np.ndarray) -> np.ndarray:
    k = SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)


def framed(photo: np.ndarray, b: Box, side: int) -> np.ndarray:
    """An object with its surroundings, inside a red rectangle."""
    h, w = photo.shape[:2]
    cut = int(min(max(96, 2.6 * max(b.w, b.h)), min(h, w)))
    x0 = int(np.clip((b.x1 + b.x2) / 2 - cut / 2, 0, w - cut))
    y0 = int(np.clip((b.y1 + b.y2) / 2 - cut / 2, 0, h - cut))
    k = side / cut
    out = cv2.resize(photo[y0:y0 + cut, x0:x0 + cut], (side, side), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(out, (max(2, int((b.x1 - 3 - x0) * k)), max(2, int((b.y1 - 3 - y0) * k))),
                  (min(side - 3, int((b.x2 + 3 - x0) * k)), min(side - 3, int((b.y2 + 3 - y0) * k))),
                  (0, 0, 255), 4, cv2.LINE_AA)
    return out


def glue(photo: np.ndarray, examples: list[tuple[np.ndarray, Box]], gap: int = 8) -> tuple[np.ndarray, int]:
    """The examples in a band on top of the photo. -> (picture, height of the band)"""
    w, n = photo.shape[1], len(examples)
    cell = (w - gap * (n + 1)) // n
    band = np.full((cell + 2 * gap + 6, w, 3), 255, np.uint8)
    band[-6:] = 0                                          # the black line: the photo starts here
    for i, (img, b) in enumerate(examples):
        x = gap + i * (cell + gap)
        band[gap:gap + cell, x:x + cell] = cv2.resize(framed(img, b, 2 * cell), (cell, cell),
                                                      interpolation=cv2.INTER_AREA)
    return np.vstack([band, photo]), band.shape[0]


def board(examples: list[tuple[np.ndarray, Box]], cell: int = 320, gap: int = 12) -> np.ndarray:
    """The examples side by side, in a picture of their own."""
    n = len(examples)
    out = np.full((cell + 2 * gap, n * cell + (n + 1) * gap, 3), 255, np.uint8)
    for i, (img, b) in enumerate(examples):
        x = gap + i * (cell + gap)
        out[gap:gap + cell, x:x + cell] = framed(img, b, cell)
    return out


# ------------------------------------------------------------------ the answer

_N = r"\s*\"?(-?\d+(?:\.\d+)?)\"?\s*"
_BOX = re.compile(rf"\[{_N},{_N},{_N},{_N}\]")
_CORNERS = re.compile(rf"\({_N},{_N}\)\s*,?\s*\({_N},{_N}\)")          # (x1, y1), (x2, y2): some models prefer it
_LABEL = re.compile(r'"(?:label|name|class|object)"\s*:\s*"([^"]*)"', re.I)


def read_answer(text: str, c: Class) -> tuple[list[list[float]], bool]:
    """Every group of four numbers, and whether the answer made sense at all.

    Works on a cut or decorated answer as well as on clean JSON. An entry labelled as something else
    (models sometimes list the houses too) is dropped."""
    out, dropped = [], 0
    for m in list(_BOX.finditer(text)) or _CORNERS.finditer(text):
        start, end = text.rfind("{", 0, m.start()), text.find("}", m.end())
        label = _LABEL.search(text[start:end]) if start >= 0 and end >= 0 else None
        if label and not any(w in label.group(1).lower() for w in c.words):
            dropped += 1
        else:
            out.append([float(v) for v in m.groups()])
    nothing = re.search(r"\[\s*\]|\bnone\b|\bthere (?:is|are) no\b|"
                        rf"\bno (?:\w+ ){{0,3}}(?:{'|'.join(c.words)})", text, re.I)
    return out, bool(out or dropped or nothing)


def to_photo(numbers: list[float], m: Model, picture: tuple[int, int], top: int, zoom: float) -> Box | None:
    """Four numbers of an answer -> a box in pixels of the photo. top = height of the band of examples;
    a box drawn on the band itself is dropped. zoom = photo pixels per pixel sent."""
    (w, h), (right, bottom) = picture, m.edges(*picture)
    xa, ya, xb, yb = (numbers[i] for i in ((1, 0, 3, 2) if m.order == "yxyx" else (0, 1, 2, 3)))
    x1, x2 = sorted((xa * (w / right), xb * (w / right)))
    y1, y2 = sorted((ya * (h / bottom), yb * (h / bottom)))
    b = Box(x1, y1, x2, y2).clip(w, h)
    if b.w < 3 or b.h < 3 or (b.y1 + b.y2) / 2 < top:
        return None
    b = Box(b.x1 * zoom, max(0.0, b.y1 - top) * zoom, b.x2 * zoom, (b.y2 - top) * zoom)
    return b if b.w >= 3 and b.h >= 3 else None


@dataclass
class Answer:
    boxes: list[Box]
    text: str
    seconds: float
    readable: bool


class Finder:
    """One model, one class, one way of asking."""

    def __init__(self, c: Class, tag: str = MODEL, way: str = "none", ollama: Ollama | None = None) -> None:
        self.c, self.model, self.way, self.ollama = c, model(tag), way, ollama or Ollama()
        self.digest = self.ollama.digest(tag)
        self.question = question(c, way, self.model)
        self.solved, self.glued, self.before = [], [], []
        if way == "dialogue":
            self.solved = [(self.question, jpeg(enlarge(photo)),
                            right_answer(c, boxes, photo.shape[1], photo.shape[0], self.model))
                           for photo, boxes in solved_photos(c)]
        elif way == "glued":
            self.glued = five_objects(c)
        elif way == "separate":
            self.before = [jpeg(board(five_objects(c)))]

    def look(self, photo: np.ndarray, listen=None) -> Answer:
        """The objects of one photo, sent whole. listen(text, boxes) is called while the model writes."""
        picture, top = enlarge(photo), 0
        if self.glued:
            picture, top = glue(picture, self.glued)
        size, zoom = (picture.shape[1], picture.shape[0]), photo.shape[1] / picture.shape[1]

        def read(text: str) -> tuple[list[Box], bool]:
            numbers, readable = read_answer(text, self.c)
            boxes: list[Box] = []
            for b in (to_photo(n, self.model, size, top, zoom) for n in numbers):
                if b and not any(iou(b, k) > 0.7 for k in boxes):      # said twice
                    boxes.append(b)
            return boxes, readable

        reply = self.ollama.ask(self.model.tag, self.question, [*self.before, jpeg(picture)], self.solved,
                                listen and (lambda text: listen(text, read(text)[0])))
        boxes, readable = read(reply.text)
        return Answer(boxes, reply.text.strip(), reply.seconds, readable)

    def search(self, photo: np.ndarray, listen=None) -> tuple[list[Box], float]:
        """The same on a photo of any size, cut in pieces if it is large. -> (boxes, seconds)"""
        found, seconds, cuts = [], 0.0, pieces(photo)
        for x, y, piece in cuts:
            def hear(text: str, boxes: list[Box], x=x, y=y) -> None:
                listen(text, found + [b.move(x, y) for b in boxes])

            answer = self.look(piece, listen and hear)
            seconds += answer.seconds
            found += [b.move(x, y) for b in answer.boxes]
        return (once(found) if len(cuts) > 1 else found), seconds

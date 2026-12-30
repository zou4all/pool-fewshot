"""A test: its photos and what counts on them, and the answers of a model, saved as they come."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .data import Box, Dataset, size_of
from .score import match, summary


class Exam:
    """The photos of a test, in a random order that never changes, and what counts on each of them.

    Half b: every photo, every label as it is on disk.
    Half a: the same, unless there is an exam_a.json. Then only the photos listed there count, with labels
    checked by eye: "wrong_labels" are labels with nothing under them, and "ignore" are spots where a box
    counts neither for nor against, such as an object that nobody had labelled."""

    def __init__(self, folder: Path, half: str) -> None:
        self.data, self.half = Dataset(folder), half
        checked = self.data.folder / "exam_a.json"
        self.notes = json.loads(checked.read_text()) if half == "a" and checked.exists() else {}
        self.photos = self.notes.get("photos") or self.data.half(half)
        if not self.notes:
            random.Random(0).shuffle(self.photos)
        self.short = self.photos[:self.notes.get("short", 0)]       # the short test: every model has taken it

    def truth(self, name: str) -> list[Box]:
        """The objects to find, cut at the edges of the photo and rounded to a tenth of a pixel."""
        wrong = self.notes.get("wrong_labels", {}).get(name, [])
        boxes = [b.clip(*size_of(self.data.path(name))).corners() for b in self.data.labels(name)]
        return [Box(*b) for b in boxes if b not in wrong and b[2] > b[0] and b[3] > b[1]]

    def ignore(self, name: str) -> list[Box]:
        spots = self.notes.get("ignore", {}).get(name, []) + self.notes.get("wrong_labels", {}).get(name, [])
        return [Box(*b) for b in spots]

    def score(self, name: str, found: list[Box]) -> tuple[list[str], list[Box]]:
        """-> (verdict on each box found, objects missed)"""
        truth, area = self.truth(name), self.notes.get("edge_area")
        verdicts, missed = match(found, truth, self.ignore(name),
                                 (*size_of(self.data.path(name)), area) if area else None)
        return verdicts, [truth[i] for i in missed]


def line(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False) + "\n"


@dataclass
class Run:
    """A text file: the first line says what was tested, then there is one line per photo. A test that was
    stopped goes on where it was."""
    path: Path
    about: dict                                  # class, half, model, examples, question...
    answers: dict = field(default_factory=dict)  # photo -> {"boxes": [...], "seconds": ...}

    @classmethod
    def read(cls, path: Path) -> "Run":
        about, *answers = Path(path).read_text(encoding="utf-8").split("\n")[:-1]      # drops a line cut by a crash
        return cls(Path(path), json.loads(about), {a["photo"]: a for a in map(json.loads, answers)})

    @classmethod
    def start(cls, folder: Path, about: dict) -> "Run":
        """A new test, or the rest of the same one."""
        model = re.sub(r"[^\w.]+", "-", about["model"])
        path = Path(folder) / about["class"] / f"half-{about['half']}_{model}_{about['examples']}.jsonl"
        if path.exists():
            run = cls.read(path)
            if any(run.about.get(k) != v for k, v in about.items() if k != "date"):
                raise SystemExit(f"{path} holds a test made with another model or another question. "
                                 "Delete it to start again.")
        else:
            run = cls(path, about)
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(line(x) for x in (run.about, *run.answers.values())), encoding="utf-8")
        return run

    def add(self, answer: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line(answer))
        self.answers[answer["photo"]] = answer

    def boxes(self, name: str) -> list[Box]:
        return [Box(*b) for b in self.answers[name]["boxes"]]

    def rows(self, exam: Exam, photos: list[str] | None = None) -> list[tuple[int, int, int]]:
        """(found, false alarms, missed) of every photo answered so far, in the order of the exam."""
        out = []
        for name in photos or exam.photos:
            if name in self.answers:
                verdicts, missed = exam.score(name, self.boxes(name))
                out.append((verdicts.count("found"), verdicts.count("false"), len(missed)))
        return out

    def summary(self, exam: Exam, photos: list[str] | None = None) -> dict:
        return summary(self.rows(exam, photos))

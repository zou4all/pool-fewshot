#!/usr/bin/env python3
"""Watch every model look at each photo, live, in your browser.

    python live.py pool                          the photos of half a, one after the other
    python live.py pool --examples               the same without any example, then with examples, two ways
    python live.py pool garden.jpg my_folder/    your own photos
    python live.py pool --replay                 the answers saved in results/: no model, no graphics card

It prints a link and opens it. For each photo, every model answers in turn, and its boxes appear while it writes.
You can pause, and click on any photo to look at it again. Ctrl+C stops everything.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import multiprocessing
import signal
import threading
import time
import webbrowser
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from aerial.classes import CLASSES, Class
from aerial.data import Box, read_photo, size_of
from aerial.draw import FOUND, box
from aerial.examples import crops
from aerial.exams import Exam, Run
from aerial.fewshot import FewShot
from aerial.models import MODELS, model
from aerial.ollama import Ollama
from aerial.page import PORT, Page
from aerial.score import f1
from aerial.vlm import WAYS, Finder, five_objects, framed, question, read_answer, solved_photos
from find import photo_files
from results import NAMES, RESULTS, USUAL, saved
from results import WAYS as WAY_NAMES

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "live"


def several(n: int, what: str) -> str:
    return f"{n} {what}" if n == 1 else f"{n} {what}s"


def lesson(c: Class, way: str) -> list[np.ndarray]:
    """The examples that come with a way of asking, as pictures."""
    if way == "dialogue":
        solved = [(photo.copy(), boxes) for photo, boxes in solved_photos(c)]
        for photo, boxes in solved:
            for b in boxes:
                box(photo, b, FOUND, thick=max(photo.shape) // 90)
        return [photo for photo, _ in solved]
    if way in ("glued", "separate"):
        return [framed(photo, b, 256) for photo, b in five_objects(c)]
    return [read_photo(f) for f in crops(c.folder / "examples")] if way == "five" else []


class Show:
    """The photos, the models, the page, and the answers so far."""

    def __init__(self, c: Class, photos: list[Path], exam: Exam | None, models: list[tuple[str, str]],
                 replay: bool = False, port: int = PORT, wifi: bool = False) -> None:
        """exam: what to compare with, or None for photos without labels. models: [(model, examples), ...]"""
        self.c, self.photos, self.exam, self.models = c, photos, exam, models
        self.done: list[dict] = [{} for _ in models]           # model -> photo -> (found, false, missed, seconds)
        self.saved: list = []
        self.folder: Path | None = None
        # with examples, the page has one row for each way of showing them: {way: its models}
        self.rows = {way: row for way in WAY_NAMES if (row := [m for m, (_, w) in enumerate(models) if w == way])}
        if not {*self.rows} - {"none", "five"}:
            self.rows = {"": list(range(len(models)))}
        rows, examples = [], []
        for way, row in self.rows.items():
            pictures = lesson(c, way)
            rows.append({"title": WAY_NAMES.get(way, "").capitalize(), "models": row,
                         "examples": list(range(len(examples), len(examples) + len(pictures)))})
            examples += pictures
        self.page = Page({
            "title": c.title, "one": c.one, "many": c.many, "scored": bool(exam), "replay": replay,
            "about": {"a": "half a", "b": "final exam"}[exam.half] if exam else "your photos",
            "photos": [f.stem for f in photos], "rows": rows,
            "models": [{"name": NAMES.get(tag, tag), "how": WAY_NAMES[way], "writes": way in WAYS}
                       for tag, way in models],
            "questions": list(dict.fromkeys(question(c, way, model(tag)) for tag, way in models if way in WAYS)),
        }, lambda i: read_photo(photos[i]), port, wifi)
        self.page.examples = examples

    def look(self, p: int) -> np.ndarray:
        """The page goes to a photo."""
        self.page.go.wait()
        self.page.send("look", p=p, size=size_of(self.photos[p]))
        return read_photo(self.photos[p])

    def state(self, m: int, p: int | None, doing: str, stopped: bool = False) -> None:
        self.page.send("state", m=m, p=p, doing=doing, stopped=stopped)

    def writer(self, m: int, p: int):
        """What a model calls while it writes. The page does not need more than 25 messages per second."""
        last = [0.0]

        def listen(text: str, boxes: list[Box]) -> None:
            if time.perf_counter() - last[0] > .04:
                last[0] = time.perf_counter()
                self.page.send("text", keep=False, m=m, p=p, text=text, boxes=[b.corners() for b in boxes])

        return listen

    def answer(self, m: int, p: int, boxes: list[Box], seconds: float, text: str = "",
               scores: np.ndarray | None = None, **more) -> None:
        """A model has finished with a photo: score it, show it, save it."""
        name = self.photos[p].stem
        verdicts, missed = self.exam.score(name, boxes) if self.exam else (["found"] * len(boxes), [])
        self.done[m][p] = verdicts.count("found"), verdicts.count("false"), len(missed), seconds
        if scores is not None:
            self.page.maps[p] = heat(scores)
        self.page.send("answer", m=m, p=p, size=size_of(self.photos[p]), text=text, seconds=seconds,
                       boxes=[b.corners() for b in boxes], verdicts=verdicts, missed=[b.corners() for b in missed],
                       map=p if scores is not None else None)
        if self.saved:
            self.saved[m]({"photo": name, "boxes": [b.corners(3) for b in boxes], "seconds": round(seconds, 2),
                           "answer": text, **more})

    def save_in(self, folder: Path, digests: dict[int, str]) -> None:
        """Exam photos: the same files as exam.py, so that results.py can read them. Your photos: a table."""
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        if self.exam:
            self.saved = [Run.start(folder, {
                "class": self.c.key, "half": "a", "model": tag, "digest": digests.get(m, ""), "examples": way,
                "question": question(self.c, way, model(tag)) if way in WAYS else "",
                "date": time.strftime("%Y-%m-%d"),
            }).add for m, (tag, way) in enumerate(self.models)]
            return
        path = folder / "boxes.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["photo", "model", "examples", "x1", "y1", "x2", "y2"])

        def rows(setting: tuple[str, str]):
            def add(answer: dict) -> None:
                with path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([answer["photo"], *setting, *(round(v, 1) for v in b)]
                                            for b in answer["boxes"])
            return add

        self.saved = [rows(setting) for setting in self.models]

    # -------------------------------------------------------------- in the terminal

    def name(self, m: int) -> str:
        tag, way = self.models[m]
        return NAMES.get(tag, tag) + (f" ({way})" if way in WAYS and "" not in self.rows else "")

    def print_photo(self, p: int) -> None:
        def cell(m: int) -> str:
            found, false, missed, _ = self.done[m][p]
            return (f"{NAMES.get(self.models[m][0], self.models[m][0])}: "
                    + (f"{found}/{found + missed} +{false}" if self.exam else f"{found} found"))

        lines = {way: "   ".join(cell(m) for m in row if p in self.done[m]) for way, row in self.rows.items()}
        print(f"{p + 1:>4}/{len(self.photos)}  {self.photos[p].stem:<32} {lines.pop('', '')}".rstrip())
        print("".join(f"{'':10}{way:<9} {line}\n" for way, line in lines.items() if line), end="", flush=True)

    def print_scores(self) -> None:
        print()
        for m, done in enumerate(self.done):
            if done:
                found, false, missed, _ = (sum(x) for x in zip(*done.values()))
                seconds = median(s for *_, s in done.values())
                score = f"{found} found"
                if self.exam:
                    score = f"F1 {f1(found, false, missed):.2f}, {score}, {false} false, {missed} missed"
                print(f"{self.name(m):<24} {several(len(done), 'photo')}: {score}"
                      + (f", {seconds:.1f} s per photo" if seconds else ""))
        if self.folder and any(self.done):
            print(f"\nAnswers: {self.folder}")


# ------------------------------------------------------------------ DINOv3

def few_shot(key: str, photos: list[Path], out) -> None:
    """In a program of its own: when it ends, the graphics card is free again for the other models."""
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        detector = FewShot.of(CLASSES[key])
        for path in photos:
            photo, start = read_photo(path), time.perf_counter()
            boxes, scores = detector.search(photo)
            out.send((boxes, time.perf_counter() - start, scores))
    except KeyboardInterrupt:
        pass
    except SystemExit as e:
        out.send(str(e))
    except Exception as e:                       # the other models go on without it
        out.send(f"DINOv3 stopped: {type(e).__name__}: {e}")


def heat(scores: np.ndarray) -> bytes:
    """The map of the scores, as a picture: from black, nothing, to yellow, the best one."""
    low, high = float(np.median(scores)), float(scores.max())
    k = np.clip((scores - low) / max(high - low, 1e-6), 0, 1)[..., None]
    return cv2.imencode(".png", (k * FOUND).astype(np.uint8))[1].tobytes()


def run_few_shot(show: Show, m: int) -> None:
    """DINOv3 is fast: it looks at all the photos first."""
    print("DINOv3 looks at all the photos first", flush=True)
    show.state(m, None, "Loading the model, which then learns from its five examples")
    context = multiprocessing.get_context("spawn")
    answers, out = context.Pipe(duplex=False)
    worker = context.Process(target=few_shot, args=(show.c.key, show.photos, out), daemon=True)
    ctrl_c = signal.signal(signal.SIGINT, signal.SIG_IGN)            # the worker listens to it once it is ready
    worker.start()
    signal.signal(signal.SIGINT, ctrl_c)
    out.close()
    try:
        for p in range(len(show.photos)):
            try:
                got = answers.recv()
            except EOFError:
                got = "DINOv3 stopped without a word: not enough memory?"
            if isinstance(got, str):
                if len(show.models) == 1:
                    raise SystemExit(got)
                print(got)
                return show.state(m, None, got, stopped=True)
            show.page.go.wait()
            boxes, seconds, scores = got
            show.answer(m, p, boxes, seconds, scores=scores)
            show.page.send("state", keep=False, m=m, p=None, doing=f"Looks at all the photos first: {p + 1}")
        worker.join()
    except KeyboardInterrupt:
        worker.join(5)                                               # it tidies up after itself
        raise


# ------------------------------------------------------------------ the models that write

def run_generative(show: Show, finders: dict[int, Finder], group: int, wait: float) -> None:
    """Photo by photo. Each model has the graphics card to itself, and changing takes seconds: the model that is
    already there goes first on the next photo, and each model can do several photos in a row (group)."""
    def look(m: int, finder: Finder, p: int) -> None:
        photo = show.look(p)
        show.state(m, p, "Looking at the photo")
        if show.exam:
            answer = finder.look(photo, show.writer(m, p))
            show.answer(m, p, answer.boxes, answer.seconds, answer.text, readable=answer.readable)
        else:
            show.answer(m, p, *finder.search(photo, show.writer(m, p)))

    turn = list(finders.items())
    for start in range(0, len(show.photos), group):
        block = range(start, min(start + group, len(show.photos)))
        for m, finder in list(turn):
            show.look(start)
            show.state(m, start, "Loading the model")
            try:
                finder.ollama.load(finder.model.tag, alone=True)
                for p in block:
                    try:
                        look(m, finder, p)
                    except SystemExit:                       # a second try, with the model loaded again
                        finder.ollama.load(finder.model.tag, alone=True)
                        look(m, finder, p)
            except SystemExit as e:                          # the others go on without it
                print(f"{show.name(m)} stopped. {e}", flush=True)
                show.state(m, None, str(e), stopped=True)
                turn.remove((m, finder))
                if not turn:
                    raise
        if not finders:
            show.look(start)
        for p in block:
            show.print_photo(p)
        turn.reverse()
        time.sleep(wait)


def replay(show: Show, answers: list[Run], wait: float) -> None:
    """The saved answers, written again, each one as fast as on the day of the test."""
    for p, path in enumerate(show.photos):
        show.look(p)
        start, left = time.perf_counter(), {}
        for m, run in enumerate(answers):
            if path.stem in run.answers:
                left[m] = run.answers[path.stem]
            else:
                show.page.send("skip", m=m, p=p)
        writers = {m: show.writer(m, p) for m in left}
        while left:
            for m, x in list(left.items()):
                boxes, text, seconds = [Box(*b) for b in x["boxes"]], x.get("answer", ""), x.get("seconds", 0)
                share = (time.perf_counter() - start) / max(seconds, 1e-6)
                if share >= 1:
                    show.answer(m, p, boxes, seconds, text)
                    del left[m]
                else:
                    text = text[:int(share * len(text))]
                    writers[m](text, boxes[:len(read_answer(text, show.c)[0])])
            time.sleep(.02)
        show.print_photo(p)
        time.sleep(wait)


# ------------------------------------------------------------------ what to show

def mixed(exam: Exam) -> list[str]:
    """The photos of the exam, in an order where the first ones are already a fair sample: photos with and without an
    object come in the same share from start to end. The short test comes first: every model has taken it."""
    out = []
    for part in (exam.short, exam.photos[len(exam.short):]):
        kinds = [[n for n in part if bool(exam.truth(n)) == full] for full in (True, False)]
        places = [((i + .5) / len(names), n) for names in kinds for i, n in enumerate(names)]
        out += [n for _, n in sorted(places, key=lambda x: x[0])]
    return out


def available(settings: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """What can run on this machine. The rest is skipped, with the way to install it."""
    installed, missing = set(), []
    if any(tag != "dinov3" for tag, _ in settings):
        try:
            installed = set(Ollama().installed())
            missing = [f"{NAMES.get(tag, tag)} is not installed: ollama pull {tag}" for tag in dict(settings)
                       if tag != "dinov3" and tag.removesuffix(":latest") not in installed]
        except SystemExit as e:
            missing = [str(e)]
    if all(importlib.util.find_spec(x) for x in ("torch", "transformers")):
        installed.add("dinov3")
    elif "dinov3" in dict(settings):
        missing.append("DINOv3 is not installed: pip install -r requirements-dinov3.txt")
    print("".join(f"{x}\n" for x in missing), end="", flush=True)
    return [(tag, way) for tag, way in settings if tag.removesuffix(":latest") in installed]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("object", choices=CLASSES)
    p.add_argument("photos", nargs="*", type=Path, help="your photos or folders; without them, the photos of half a")
    p.add_argument("--models", nargs="+", default=[*MODELS, "dinov3"], metavar="MODEL",
                   help=f"default: all the tested ones, {' '.join(MODELS)} dinov3")
    p.add_argument("--examples", nargs="*", choices=WAYS, default=["none"], metavar="WAY",
                   help=f"how examples are shown to the generative models: {', '.join(WAYS)}; without a value, "
                        "the first three")
    p.add_argument("--limit", type=int, help="stop after this many photos")
    p.add_argument("--wait", type=float, default=2, help="seconds to look at a photo before the next one")
    p.add_argument("--group", type=int, default=1, help="photos in a row for each model: faster on a small card")
    p.add_argument("--replay", action="store_true", help="show the answers saved in results/")
    p.add_argument("--half", choices=["a", "b"], default="a", help="with --replay: b shows the final exam")
    p.add_argument("--wifi", action="store_true", help="open the page to your local network, to watch on a phone")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    if a.half == "b" and not a.replay:
        p.error("half b is the final exam: take it with exam.py, or watch the saved answers with --replay")
    if a.photos and a.replay:
        p.error("--replay shows the answers saved in results/, not your photos")

    c = CLASSES[a.object]
    exam = None if a.photos else Exam(c.folder, a.half)
    photos = ([exam.data.path(n) for n in mixed(exam)] if exam else photo_files(a.photos))[:a.limit]
    if not photos:
        p.error("no photo there")
    ways = a.examples or USUAL
    models = [(tag, way) for tag in a.models for way in (["five"] if tag == "dinov3" else ways)]
    done = saved(RESULTS, c.key, a.half)
    models = [setting for setting in models if setting in done] if a.replay else available(models)
    if not models:
        raise SystemExit("There is no saved answer for this in results/." if a.replay else
                         "No model can run here. To watch the saved answers, add --replay.")
    ollama = Ollama()
    finders = {m: Finder(c, tag, way, ollama) for m, (tag, way) in enumerate(models)
               if tag != "dinov3" and not a.replay}

    turns = len({finder.model.tag for finder in finders.values()}) > 1 and a.group == 1

    show = Show(c, photos, exam, models, a.replay, a.port, a.wifi)
    taken = finders and 0 < a.port != show.page.server.server_port
    print(f"{c.title}, {several(len(photos), 'photo')}, {several(len(dict(models)), 'model')}\n\n"
          + "\n".join(f"  {link}" for link in show.page.links) + "\n"
          + (f"\nPort {a.port} is taken, probably by another live page. Two of them at work slow each other down.\n"
             if taken else "")
          + ("\nEach generative model gets the graphics card to itself, and changing takes a few seconds.\n"
             "--group 10 is much faster: ten photos in a row for each one.\n" if turns else "")
          + ("\nfound/objects +false alarms\n" if exam else ""), flush=True)
    if not a.no_browser:
        webbrowser.open(show.page.links[0])
    try:
        if a.replay:
            replay(show, [done[setting] for setting in models], a.wait)
        else:
            show.save_in(OUT / time.strftime("%Y-%m-%d_%H-%M-%S"),        # a new folder each time
                         {m: finder.digest for m, finder in finders.items()})
            if ("dinov3", "five") in models:
                if finders:
                    ollama.unload()                  # DINOv3 needs the graphics card first
                run_few_shot(show, models.index(("dinov3", "five")))
            run_generative(show, finders, max(1, a.group), a.wait)
        show.page.send("end")
        show.print_scores()
        print("\nThe page stays open until Ctrl+C.", flush=True)
    except KeyboardInterrupt:
        return show.print_scores()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()

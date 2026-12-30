#!/usr/bin/env python3
"""Checks that need no model, no graphics card and no network.

    python tests/test_offline.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import requests

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "tools")]

import live  # noqa: E402
import results  # noqa: E402
from aerial import ign  # noqa: E402
from aerial.classes import CLASSES  # noqa: E402
from aerial.data import Box, Dataset, half, place_of, size_of, write_labels  # noqa: E402
from aerial.dinov3 import Prototype, RawPixels, Scale  # noqa: E402
from aerial.examples import picked  # noqa: E402
from aerial.exams import Exam, Run  # noqa: E402
from aerial.fewshot import FewShot  # noqa: E402
from aerial.head import learn  # noqa: E402
from aerial.models import MODELS, Model  # noqa: E402
from aerial.ollama import Ollama  # noqa: E402
from aerial.pieces import pieces  # noqa: E402
from aerial.score import average_precision, gain, match, summary  # noqa: E402
from aerial.vlm import WAYS, Finder, question, read_answer, right_answer, to_photo  # noqa: E402
from exam import compare  # noqa: E402

POOL = CLASSES["pool"]


# ------------------------------------------------------------------ data and scores

def test_a_place_is_never_in_both_halves():
    names = [f"golf-{i:02d}_t_{x}_448" for i in range(7) for x in (0, 448)] + ["cannes-1", "cannes-2"]
    a, b = half(names, "a"), half(names, "b")
    assert sorted(a + b) == sorted(names) and not {place_of(n) for n in a} & {place_of(n) for n in b}
    for c in CLASSES.values():
        data = Dataset(c.folder)
        assert len(data.half("a")) + len(data.half("b")) == len(data.names)


def test_every_label_and_example_has_its_photo():
    for c in CLASSES.values():
        data = Dataset(c.folder)
        labels = {f.stem for f in (c.folder / "labels").glob("*.txt")}
        notes, a = Exam(c.folder, "a").notes, set(data.half("a"))
        assert labels <= set(data.names) and all(data.labels(n) for n in labels)
        solved = {e["photo"] for way in ("dialogue", "glued") for e in notes.get(way, [])}
        assert solved | set(notes.get("photos", [])) <= a, "half b must stay out of the choices"
        assert not solved & set(notes.get("photos", [])), "an example must not be in the test"
        if (c.folder / "examples").exists():
            assert {name for name, _ in picked(data)} <= a and len(picked(data)) == 5


def test_score():
    truth = [Box(0, 0, 10, 10), Box(20, 20, 40, 40)]
    found = [Box(1, 1, 11, 11), Box(0, 0, 10, 10), Box(60, 60, 70, 70), Box(80, 80, 90, 90)]
    verdicts, missed = match(found, truth, ignore=[Box(80, 80, 90, 90)])
    assert verdicts == ["found", "false", "false", "ignored"] and missed == [1]
    assert match([Box(0, 50, 4, 60)], [], edge=(100, 100, 50))[0] == ["ignored"]      # a scrap at the edge
    assert gain([(1, 1, 0), (0, 0, 1)], [(1, 1, 0), (0, 0, 1)]) == (0, 0, 0)
    change, low, high = gain([(1, 1, 0)] * 20 + [(1, 0, 0)] * 5, [(1, 0, 0)] * 25)      # no more false alarm
    assert 0 < low < change < high < 1
    s = summary([(1, 1, 0), (0, 0, 1), (2, 0, 0)])
    assert abs(s["f1"] - 6 / 8) < 1e-9 and s["low"] <= s["f1"] <= s["high"]
    photos = [([(truth[0], .9), (Box(60, 60, 70, 70), .8), (truth[1], .7)], truth)]
    assert abs(average_precision(photos) - (.5 + .5 * 2 / 3)) < 1e-9


# ------------------------------------------------------------------ the generative model

def test_reading_an_answer():
    one = '{"bbox_2d": [100, 200, 300, 400], "label": "swimming pool"}'
    assert read_answer(f"[{one}]", POOL) == ([[100, 200, 300, 400]], True)
    house = '{"bbox_2d": [1, 2, 3, 4], "label": "house"}'
    assert read_answer(f"```json\n[{one}, {house}]\n```", POOL) == ([[100, 200, 300, 400]], True)
    assert read_answer(f"[{one}, {one[:30]}", POOL) == ([[100, 200, 300, 400]], True)          # cut
    assert read_answer("[]", POOL) == ([], True)
    assert read_answer("There is no swimming pool.", POOL) == ([], True)
    assert read_answer("I am not sure.", POOL) == ([], False)


def test_every_model_writes_a_box_its_own_way():
    truth, sent = Box(120, 40, 180, 90), (1024, 683)                       # on a photo of 600 x 400 pixels
    others = [Model("", "", box=box, order=order, unit=unit) for box in ("bbox_2d", "box_2d")
              for order in ("xyxy", "yxyx") for unit in ("1000", "1", "px")]
    for m in [*MODELS.values(), *others]:
        assert all(f'"{m.box}": [' in question(POOL, way, m) for way in WAYS)
        (numbers,), readable = read_answer(right_answer(POOL, [truth], 600, 400, m), POOL)
        box = to_photo(numbers, m, sent, 0, 600 / 1024)
        assert readable and max(abs(a - b) for a, b in zip(box.corners(), truth.corners())) < 1, m


def test_every_tested_model_is_kept():
    """This is a research project: a model that did badly is a result too."""
    done = results.runs(results.RESULTS, "a", short=True)
    assert {tag for tag, _ in done} >= {*MODELS, "dinov3", "blue-filter"}
    assert all(m.name in results.short(results.RESULTS) for m in MODELS.values())


class PretendOllama:
    """Listens like Ollama and gives the right answer for the photos it knows. Its graphics card has room for one model:
    of a second one, only half goes in. huge:9b never goes in whole."""

    def __enter__(self):
        me = self
        self.asked, self.answer = [], lambda body: "[]"
        self.memory, self.loads = {}, []                      # {model: its share on the card}, models put in memory

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, *parts):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"".join(json.dumps(p).encode() + b"\n" for p in parts))

            def do_GET(self):
                self.reply({"models": [{"name": name, "size": 100, "size_vram": 100 * share}
                                       for name, share in me.memory.items()] if self.path == "/api/ps" else
                                      [{"name": "pretend:1b", "digest": "0123456789abcdef"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/generate":                     # only to load a model, or to take it out
                    name = body["model"]
                    if body["keep_alive"] == 0:
                        del me.memory[name]
                    elif name not in me.memory:
                        me.loads.append(name)
                        me.memory[name] = .5 if me.memory or name == "huge:9b" else 1
                    return self.reply({"done": True})
                me.asked.append(body)
                text = me.answer(body)
                if text is None:
                    return self.reply({"error": "no more memory"})
                self.reply({"message": {"content": text[:9]}}, {"message": {"content": text[9:]}},
                           {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 9})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Ollama()
        self.client.url = f"http://127.0.0.1:{self.server.server_port}"
        self.client.rest = 0
        return self

    def __exit__(self, *_):
        self.server.shutdown()


def test_a_model_gets_the_whole_graphics_card():
    said = io.StringIO()
    with PretendOllama() as ollama, contextlib.redirect_stdout(said):
        load, memory, loads = ollama.client.load, ollama.memory, ollama.loads
        load("one:1b")
        load("one:1b")
        assert memory == {"one:1b": 1} and loads == ["one:1b"]
        load("two:1b")                                       # half of it, next to the first one: second try, alone
        assert memory == {"two:1b": 1} and loads[1:] == ["two:1b", "two:1b"]
        load("one:1b", alone=True)
        assert memory == {"one:1b": 1} and loads[3:] == ["one:1b"] and not said.getvalue()
        for _ in range(3):
            load("huge:9b", alone=True)                      # a second try the first time, then it is known
            load("one:1b", alone=True)
        assert loads[4:] == ["huge:9b"] + ["huge:9b", "one:1b"] * 3
        assert said.getvalue() == "huge:9b: 50% on the graphics card, the rest on the processor\n"


def test_the_whole_exam_with_a_model_that_is_always_right():
    exam = Exam(POOL.folder, "a")
    names = exam.photos[:6]
    with PretendOllama() as ollama, tempfile.TemporaryDirectory() as tmp:
        for way, turns, pictures in (("none", 1, 1), ("dialogue", 9, 1), ("glued", 1, 1), ("separate", 1, 2)):
            finder = Finder(POOL, "pretend:1b", way, ollama.client)
            run = Run.start(Path(tmp), {"class": "pool", "half": "a", "model": "pretend:1b", "examples": way})
            for name in names:
                photo = exam.data.photo(name)
                h, w = photo.shape[:2]
                top = 0
                if way == "glued":                    # below the band, in the numbers of the whole picture
                    from aerial.vlm import enlarge, glue
                    picture, top = glue(enlarge(photo), finder.glued)
                    k = w / picture.shape[1]
                    boxes = [Box(b.x1, b.y1 + top * k, b.x2, b.y2 + top * k) for b in exam.truth(name)]
                    h = picture.shape[0] * k
                else:
                    boxes = exam.truth(name)
                ollama.answer = lambda body, text=right_answer(POOL, boxes, w, h): text
                answer = finder.look(photo)
                run.add({"photo": name, "boxes": [b.corners(3) for b in answer.boxes], "seconds": 0, "readable": True})
            body = ollama.asked[-1]
            assert body["options"]["temperature"] == 0 and body["think"] is False
            assert len(body["messages"]) == turns and len(body["messages"][-1]["images"]) == pictures
            with run.path.open("a") as f:
                f.write('{"photo": "cut by a cra')          # the machine stopped here
            run = Run.start(Path(tmp), run.about)
            s = Run.read(run.path).summary(exam)
            assert s["missed"] == s["false"] == 0 and s["found"] == sum(len(exam.truth(n)) for n in names), (way, s)


def test_a_run_is_compared_with_the_published_answers():
    exam = Exam(POOL.folder, "a")
    published = results.saved(results.RESULTS, "pool", "a")[results.FINAL]
    names = exam.photos[:10]
    run = Run(Path("mine.jsonl"), published.about, {n: dict(published.answers[n]) for n in names})
    assert "same result as yours on 10 of them" in compare(exam, run, published)
    name = next(n for n in names if exam.truth(n))
    run.answers[name]["boxes"] = [[0, 0, 5, 5]]                             # a false alarm, and everything missed
    text = compare(exam, run, published)
    assert "same result as yours on 9 of them" in text and f"published, {name}: " in text


def test_a_large_photo_is_cut_and_put_back_together():
    for size in ((512, 512), (640, 500), (1000, 700), (3000, 1024)):
        cover = np.zeros(size[::-1], int)
        for _, _, piece in pieces(cover):
            piece += 1
            assert max(piece.shape) <= 640
        assert cover.min() >= 1
    photo = np.full((512, 960, 3), 90, np.uint8)
    with PretendOllama() as ollama:
        finder = Finder(POOL, "pretend:1b", ollama=ollama.client)
        truth = Box(470, 200, 500, 240)               # in the part that both pieces share
        cuts = iter(pieces(photo))

        def answer(_):
            x, y, piece = next(cuts)
            return right_answer(POOL, [truth.move(-x, -y)], piece.shape[1], piece.shape[0])

        ollama.answer = answer
        boxes, _ = finder.search(photo)
        assert len(ollama.asked) == 2 and len(boxes) == 1 and abs(boxes[0].x1 - truth.x1) < 1.5


# ------------------------------------------------------------------ the live page

def test_the_live_page():
    exam, web = Exam(POOL.folder, "a"), requests.Session()
    web.trust_env = False                            # no proxy for this machine
    photos = [exam.data.path(n) for n in live.mixed(exam)[:3]]
    models = [("pretend:1b", "none"), ("pretend:1b", "dialogue")]

    def browser(link: str) -> list[dict]:
        """Everything that a browser receives until the end."""
        out = []
        with web.get(f"{link}/events", stream=True, timeout=30) as r:
            for line in r.iter_lines(chunk_size=1):              # without waiting for more
                out += [json.loads(line[6:])] if line.startswith(b"data: ") else []
                if out and out[-1]["is"] == "end":
                    return out

    with PretendOllama() as ollama, tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool, \
            contextlib.redirect_stdout(io.StringIO()):
        texts = iter([right_answer(POOL, exam.truth(f.stem), *size_of(f)) for f in photos for _ in models])
        ollama.answer = lambda _: next(texts)
        show = live.Show(POOL, photos, exam, models, port=0)
        show.save_in(Path(tmp), {})
        link = show.page.links[0]
        early = pool.submit(browser, link)
        while not show.page.listeners:
            time.sleep(.01)
        finders = {m: Finder(POOL, model, way, ollama.client) for m, (model, way) in enumerate(models)}
        live.run_generative(show, finders, group=1, wait=0)
        show.page.send("end")
        seen = early.result()
        assert any(m["is"] == "text" and m["text"] for m in seen), "the page must show the answer as it is written"
        assert [(r["models"], r["examples"]) for r in seen[0]["rows"]] == [([0], []), ([1], [0, 1, 2, 3])]
        assert [web.get(f"{link}/example/{i}").status_code for i in (3, 4)] == [200, 404]
        assert [m for m in seen if m["is"] != "text"] == browser(link), "a late browser must get everything"

        saved = [Run.read(Path(tmp) / "pool" / f"half-a_pretend-1b_{way}.jsonl") for _, way in models]
        del saved[1].answers[photos[2].stem]                                 # a model tested on fewer photos
        again = live.Show(POOL, photos, exam, models, replay=True, port=0)
        live.replay(again, saved, wait=0)
        again.page.send("end")
        replayed = browser(again.page.links[0])
        assert [(m["m"], m["p"]) for m in replayed if m["is"] == "skip"] == [(1, 2)]
        for messages, n in ((seen, 6), (replayed, 5)):
            answers = {(m["m"], m["p"]): m for m in messages if m["is"] == "answer"}
            assert len(answers) == n and not any(m["missed"] for m in answers.values())
            assert {v for m in answers.values() for v in m["verdicts"]} == {"found"}

        small = cv2.imdecode(np.frombuffer(web.get(f"{link}/photo/0?side=100").content, np.uint8), 1)
        assert max(small.shape) == 100 and web.get(f"{link}/photo/9").status_code == 404
        assert web.get(link, headers={"Host": "elsewhere.example"}).status_code == 403
        web.post(f"{link}/pause")
        assert not show.page.go.is_set()
        web.post(f"{link}/go")
        assert show.page.go.is_set()


def test_a_model_that_fails_does_not_stop_the_others():
    exam, said, models = Exam(POOL.folder, "a"), io.StringIO(), [("pretend:1b", way) for way in WAYS[:3]]
    photos, broken = [exam.data.path(n) for n in exam.photos[:3]], [True]

    def answer(body: dict) -> str | None:
        if len(body["messages"]) > 1:                        # with solved photos: always
            return None
        return None if "band" in body["messages"][0]["content"] and broken and broken.pop() else "[]"      # once

    with PretendOllama() as ollama, contextlib.redirect_stdout(said):
        ollama.answer = answer
        show = live.Show(POOL, photos, exam, models, port=0)
        live.run_generative(show, {m: Finder(POOL, *x, ollama.client) for m, x in enumerate(models)}, group=2, wait=0)
    assert [len(done) for done in show.done] == [3, 0, 3] and not broken
    assert "pretend:1b (dialogue) stopped. Ollama says: no more memory" in said.getvalue()


# ------------------------------------------------------------------ the few-shot detector

def test_the_few_shot_detector_on_made_up_photos():
    """Beige discs to find among grey ones of the same brightness, from five examples."""
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "tiles").mkdir()
        (folder / "labels").mkdir()
        for k in range(40):
            img = np.clip((60, 125, 70) + rng.normal(0, 8, (256, 256, 3)), 0, 255).astype(np.uint8)
            boxes, taken = [], []
            for colour, label in [((150, 180, 190), True)] * (k % 3) + [((190, 180, 150), False)] * 2:
                while True:
                    x, y = (int(v) for v in rng.integers(30, 226, 2))
                    if all(math.hypot(x - a, y - b) > 50 for a, b in taken):
                        break
                taken.append((x, y))
                cv2.circle(img, (x, y), 14, colour, -1)
                if label:
                    boxes.append(Box(x - 14, y - 14, x + 15, y + 15))
            cv2.imwrite(str(folder / "tiles" / f"p-{k:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 98])
            if boxes:
                write_labels(folder / "labels" / f"p-{k:03d}.txt", boxes, 256, 256)
        data, encoder, scale = Dataset(folder), RawPixels(), Scale(29)
        examples = [(n, data.labels(n)[0]) for n in data.half("a") if data.labels(n)][:5]
        head = learn(encoder, data, examples, scale)
        assert not head.seen & set(data.half("b"))
        crops = [data.photo(n)[int(b.y1):int(b.y2), int(b.x1):int(b.x2)] for n, b in examples]
        for scorer in (Prototype(encoder, crops, [], scale), head):
            detector = FewShot(encoder, scorer, scale, None, "", 5)
            found = [(detector.look(data.photo(n))[0], data.labels(n)) for n in data.half("b")]
            assert average_precision(found) >= .9, type(scorer)
            boxes, scores = detector.search(data.photo("p-001"))
            assert boxes == [b for b, _ in detector.look(data.photo("p-001"))[0]] and scores.ndim == 2


# ------------------------------------------------------------------ the tools that made the data

def test_a_place_on_the_map():
    lat, lon = ign.to_degrees(*ign.to_pixels(48.8472, 2.2492))
    assert abs(lat - 48.8472) < 1e-9 and abs(lon - 2.2492) < 1e-9
    x, y = (int(v) for v in ign.to_pixels(lat, lon))
    keep = ign.fetch_square

    def square(col, row, zoom, http):                 # one white spot, at this place
        img = np.zeros((256, 256, 3), np.uint8)
        if (x // 256, y // 256) == (col, row):
            img[y % 256, x % 256] = 255
        return img

    try:
        ign.fetch_square = square
        photo, x0, y0 = ign.photo_at(lat, lon, 100)
    finally:
        ign.fetch_square = keep
    (row, col), = np.argwhere(photo[:, :, 0])
    assert (x0 + col, y0 + row) == (x, y) and abs(col - photo.shape[1] / 2) <= 1 and abs(row - photo.shape[0] / 2) <= 1
    assert abs(photo.shape[0] * ign.resolution(lat) - 100) < 1


def test_labels_from_a_map():
    import osm_labels
    x0, y0 = ign.to_pixels(43.61, 3.87)
    courts = [(x0 + x, y0 + y, x0 + x + 160, y0 + y + 79) for x, y in
              [(0, 0), (0, 90), (3000, 0), (0, 6000), (3000, 6000), (6000, 3000), (6000, 9000), (9000, 9000)]]
    corner = [dict(zip(("lat", "lon"), ign.to_degrees(x, y))) for c in courts
              for x, y in ((c[0], c[1]), (c[2], c[1]), (c[2], c[3]), (c[0], c[3]))]
    answer = {"elements": [{"type": "way", "id": i, "geometry": corner[4 * i:4 * i + 4]} for i in range(len(courts))]}

    def square(col, row, zoom, http):
        img = np.full((256, 256, 3), 90, np.uint8)
        for c in courts:
            p = [round(v - o * 256) for v, o in zip(c, (col, row, col, row))]
            cv2.rectangle(img, (p[0], p[1]), (p[2] - 1, p[3] - 1), (40, 160, 200), -1)
        return img

    keep = osm_labels.HERE, osm_labels.ask_map, ign.fetch_square, sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        try:
            osm_labels.HERE, osm_labels.ask_map, ign.fetch_square = Path(tmp), lambda *_: answer, square
            sys.argv = ["osm_labels.py", "court", "--area", "Montpellier", "--tag", "sport=tennis"]
            osm_labels.main()
        finally:
            osm_labels.HERE, osm_labels.ask_map, ign.fetch_square, sys.argv = keep
        data = Dataset(Path(tmp) / "data" / "court")
        assert len({place_of(n) for n in data.names}) >= 6 and data.half("a") and data.half("b")
        for n in data.names:
            painted = data.photo(n)[:, :, 2] > 150
            assert not painted.any() or data.labels(n), "an object on a photo said to be empty"
            for b in data.labels(n):
                part = painted[round(b.y1):round(b.y2), round(b.x1):round(b.x2)]
                assert part.mean() > .97, "a box beside its object"


def test_labels_from_outlines():
    import import_bdappv
    with tempfile.TemporaryDirectory() as tmp:
        mask = np.zeros((400, 400), np.uint8)
        mask[50:60, 30:71] = mask[62:72, 30:71] = 255                # two rows 2 pixels apart: one group
        mask[300:330, 20:50] = 255
        mask[5:7, 5:7] = 255                                         # a speck
        with zipfile.ZipFile(f"{tmp}/bdappv.zip", "w") as z:
            for k in range(6):
                z.writestr(f"bdappv/ign/img/AB_{k}.png", cv2.imencode(".png", mask // 2 + 60)[1].tobytes())
                if k < 4:
                    z.writestr(f"bdappv/ign/mask/AB_{k}.png", cv2.imencode(".png", mask)[1].tobytes())
        keep = sys.argv
        try:
            sys.argv = ["import_bdappv.py", "--zip", f"{tmp}/bdappv.zip", "--out", f"{tmp}/solar",
                        "--with-panels", "4", "--without", "2"]
            import_bdappv.main()
        finally:
            sys.argv = keep
        data = Dataset(Path(tmp) / "solar")
        boxes = sorted(sorted(b.corners() for b in data.labels(n)) for n in data.names)
        assert boxes == [[], []] + [[[20, 300, 50, 330], [30, 50, 71, 72]]] * 4


# ------------------------------------------------------------------ the pages

def test_the_numbers_of_the_pages_come_from_the_answers():
    pages = "".join((HERE / p).read_text(encoding="utf-8") for p in ("README.md", "docs/RESULTS.md"))
    for name, make in results.TABLES.items():
        assert f"<!-- {name} -->\n{make(results.RESULTS)}\n<!-- end -->" in pages, f"python results.py --write ({name})"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name[5:].replace("_", " "))

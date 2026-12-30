#!/usr/bin/env python3
"""Recompute every table of the README and of docs/RESULTS.md from the answers saved in results/.

    python results.py              print the tables (no model, no graphics card)
    python results.py --write      put them back in README.md and docs/RESULTS.md
    python results.py outputs      your own answers, made with exam.py (live.py: the folder that it prints)
"""
from __future__ import annotations

import argparse
import csv
import re
from functools import cache
from inspect import getdoc
from pathlib import Path
from statistics import mean, median

from aerial.classes import CLASSES
from aerial.data import place_of
from aerial.exams import Exam, Run
from aerial.models import MODELS
from aerial.score import gain

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FINAL = ("qwen3-vl:4b-instruct", "none")                 # the setting chosen on half a
NAMES = {**{tag: m.name for tag, m in MODELS.items()}, "dinov3": "DINOv3", "blue-filter": "Blue filter (no AI)"}
WAYS = {"none": "no example", "dialogue": "four solved photos first", "glued": "five examples glued on the photo",
        "separate": "five examples in a picture of their own", "five": "five examples"}
USUAL = "none", "dialogue", "glued"               # five examples in a picture of their own confused every model
TITLES = [c.title for c in CLASSES.values()]


# ------------------------------------------------------------------ what is in results/

@cache
def exam(key: str, half: str) -> Exam:
    return Exam(CLASSES[key].folder, half)


@cache
def saved(folder: Path, key: str, half: str) -> dict[tuple, Run]:
    """Every test of one class on one half, finished or not: {(model, examples): answers}"""
    found = [Run.read(path) for path in (folder / key).glob(f"half-{half}_*.jsonl")]
    return {(run.about["model"], run.about["examples"]): run for run in found}


@cache
def runs(folder: Path, half: str, short: bool = False) -> dict[tuple, dict[str, tuple[Run, dict]]]:
    """Every finished test of one half: {(model, examples): {class: (answers, score)}}, in the order of the
    tables. short: only the first photos of half a, the short test that every model has taken."""
    out: dict = {}
    for key in CLASSES:
        photos = exam(key, half).short if short else exam(key, half).photos
        for setting, run in saved(folder, key, half).items():
            if photos and set(photos) <= set(run.answers):
                out.setdefault(setting, {})[key] = run, run.summary(exam(key, half), photos)
    return {setting: out[setting] for setting in sorted(out, key=rank)}


def rank(setting: tuple[str, str]) -> tuple:
    """The order of the tables: the one of models.json, then the one of the ways of showing examples."""
    model, way = setting
    return (list(NAMES).index(model) if model in NAMES else len(NAMES)), model, list(WAYS).index(way)


def read_csv(name: str) -> list[dict]:
    """Numbers measured before this repository, with a longer version of this code."""
    with (RESULTS / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@cache
def dinov3() -> list[dict]:
    """The scores of DINOv3 on half b. A row with three scores is three random draws of the examples."""
    return [{**row, "AP@0.3": [float(v) for v in row["AP@0.3"].split()]} for row in read_csv("dinov3")]


def dinov3_final(key: str) -> dict | None:
    """The best few-shot detector that got a threshold on half a: objects found, false alarms, F1."""
    for row in dinov3():
        if row["class"] == key and row["final"]:
            found, false, missed = int(row["found"]), int(row["false"]), int(row["missed"])
            return {"found": found, "false": false, "f1": 2 * found / (2 * found + false + missed)}
    return None


def first_photo(key: str) -> str:
    """The first photo of the final exam, which is in random order, with at least two objects."""
    e = exam(key, "b")
    return next(n for n in e.photos if len(e.truth(n)) >= 2)


# ------------------------------------------------------------------ the tables

def table(head: list[str], rows: list[list], left: int = 1) -> str:
    """Markdown. The first `left` columns are words, the others are numbers."""
    lines = [head, ["---"] * left + ["---:"] * (len(head) - left), *rows]
    return "\n".join("| " + " | ".join(str(x) for x in line) + " |" for line in lines)


def interval(s: dict) -> str:
    return f"({s['low']:.2f}–{s['high']:.2f})"


def halves(_: Path) -> str:
    """The data."""
    rows = []
    for key, c in CLASSES.items():
        row, data = [c.title], exam(key, "b").data
        for names in (data.half("a"), data.half("b")):
            labels = [data.labels(n) for n in names]
            row += [len({place_of(n) for n in names}), len(names), labels.count([]), sum(map(len, labels))]
        rows.append(row)
    columns = ["photos", "of which empty", "objects"]
    return table(["", "half a: places", *columns, "half b: places", *columns], rows)


def recipes(_: Path) -> str:
    """Half b, DINOv3, AP@0.3: the recipe that worked on pools, then the two changes."""
    rows = []
    for name, method, random in (("recipe of v2: likeness to five examples", "prototype", False),
                                 ("linear classifier, five examples", "linear", False),
                                 ("linear classifier, 5 to 20 examples drawn at random", "linear", True)):
        row = [name]
        for key in CLASSES:
            means = sorted(mean(r["AP@0.3"]) for r in dinov3()
                           if (r["class"], r["method"], "random" in r["examples"]) == (key, method, random))
            row.append("–".join(f"{v:.2f}" for v in dict.fromkeys(means[:1] + means[-1:])) or "not tried")
        rows.append(row)
    return table(["", *TITLES], rows)


def draws(_: Path) -> str:
    """Half b, DINOv3 with the linear classifier, AP@0.3: the luck of the draw."""
    rows = [[CLASSES[r["class"]].title, r["examples"].split()[0], *(f"{v:.2f}" for v in r["AP@0.3"]),
             f"**{mean(r['AP@0.3']):.2f}**"] for r in dinov3() if "random" in r["examples"]]
    return table(["", "examples", "draw 0", "draw 1", "draw 2", "mean"], rows)


def answer(folder: Path) -> str:
    """What the model wrote for the tennis photo at the top of the README."""
    done = runs(folder, "b").get(FINAL, {})
    if "tennis" not in done:
        return ""
    text = done["tennis"][0].answers[first_photo("tennis")]["answer"]
    text = re.sub(r"```(json)?", "", text).strip()                       # the model sometimes adds a fence
    return "```json\n" + re.sub(r"\}\s*,\s*\{", "},\n {", text) + "\n```"


def final(folder: Path) -> str:
    """Half b, once, with the setting chosen on half a."""
    rows = []
    for key, (_, s) in runs(folder, "b").get(FINAL, {}).items():
        d = dinov3_final(key)
        rows.append([CLASSES[key].title, s["photos"], s["found"] + s["missed"],
                     s["found"], s["false"], f"**{s['f1']:.2f}** {interval(s)}",
                     *([d["found"], d["false"], f"{d['f1']:.2f}"] if d else ["", "", ""])])
    return table(["", "photos", "objects", "Qwen3-VL found", "false alarms", "F1 (95 % interval)",
                  "DINOv3 found", "false alarms", "F1"], rows)


def details(folder: Path) -> str:
    """Half b, everything else."""
    rows = []
    for key, (run, s) in runs(folder, "b").get(FINAL, {}).items():
        empty = [n for n in exam(key, "b").photos if not exam(key, "b").truth(n)]
        rows.append([CLASSES[key].title, f"{s['precision']:.2f}", f"{s['recall']:.2f}", s["missed"], s["false"],
                     f"{sum(len(run.boxes(n)) for n in empty)} on {len(empty)} photos",
                     sum(not a["readable"] for a in run.answers.values()),
                     f"{median(a['seconds'] for a in run.answers.values()):.1f} s"])
    return table(["", "precision", "recall", "missed", "false alarms", "of which on photos without label",
                  "unreadable answers", "time per photo"], rows)


def on_pools(folder: Path, keep: tuple[str, ...]) -> tuple[list[str], dict[tuple, list]]:
    """The 96 photos of pools of half a -> (titles, {setting: its cells}). An empty photo has no pool."""
    e, rows = exam("pool", "a"), {}
    empty = [n for n in e.photos if not e.truth(n)]
    for (tag, way), done in runs(folder, "a").items():
        if "pool" in done and way in keep:
            run, s = done["pool"]
            seconds = [a["seconds"] for a in run.answers.values() if a.get("seconds")]
            rows[tag, way] = [f"{s['f1']:.2f} {interval(s)}", s["found"], s["false"],
                              sum(false > 0 for _, false, _ in run.rows(e, empty)),
                              f"{median(seconds):.1f} s" if seconds else "–"]
    pools = sum(len(e.truth(n)) for n in e.photos)
    return ["F1", f"pools found,<br>of {pools}", "false<br>alarms", f"empty photos<br>with a box,<br>of {len(empty)}",
            "time per<br>photo"], rows


def tested(folder: Path) -> str:
    """Half a, pools: every model that was tested, on the same photos, without any example if it can do without.
    F1 comes with its 95 % interval."""
    titles, rows = on_pools(folder, ("none", "five"))
    return table(["", *titles], [[NAMES.get(tag, tag) + (", five examples" if way == "five" else ""), *cells]
                                 for (tag, way), cells in rows.items()])


def pools(folder: Path) -> str:
    """Half a, pools: the generative models without and with examples. The gain is the change of F1 against no
    example, on the same photos, with its 95 % interval."""
    (_, *titles, _), rows = on_pools(folder, USUAL)
    done, out = runs(folder, "a"), []
    short = {"none": "no example", "dialogue": "four solved photos", "glued": "five glued examples"}
    for (tag, way), (_, *cells, _) in rows.items():
        if tag in MODELS:
            change = "–"
            if way != "none" and (tag, "none") in rows:
                before, after = (done[tag, w]["pool"][0].rows(exam("pool", "a")) for w in ("none", way))
                change = "{:+.2f} ({:+.2f} to {:+.2f})".format(*(round(x, 2) + 0. for x in gain(before, after)))
            out.append([NAMES[tag], short[way], f"{done[tag, way]['pool'][1]['f1']:.2f}", change, *cells])
    return table(["", "", "F1", "gain", *titles], out, left=2)


def short(folder: Path) -> str:
    """Half a, pools, the first 30 photos, F1 with its 95 % interval: five examples in a picture of their own."""
    done = {setting: row["pool"][1] for setting, row in runs(folder, "a", short=True).items() if "pool" in row}
    ways = "none", "separate"
    return table(["", *(WAYS[way] for way in ways)],
                 [[NAMES.get(tag, tag), *(f"{done[tag, way]['f1']:.2f} {interval(done[tag, way])}" for way in ways)]
                  for tag in dict.fromkeys(tag for tag, _ in done) if all((tag, way) in done for way in ways)])


def judge(_: Path) -> str:
    """The same models as judges: is the object in the red frame a pool, a tennis court...? The score is the mean of
    two shares: the objects kept, and the look-alikes rejected. 0.5 is chance, 1 is perfect."""
    scores: dict = {}
    for r in read_csv("judge"):
        scores.setdefault((r["model"], r["examples"]), {})[r["class"], r["exam"]] = f"{float(r['score']):.2f}"
    columns = [("pool", "short"), *((key, "full") for key in CLASSES)]
    rows = [[NAMES.get(tag, tag), WAYS[way], *(scores[tag, way].get(c, "–") for c in columns)]
            for tag, way in sorted(scores, key=rank)]
    return table(["", "", "Pools, short test", *TITLES], rows, left=2)


def dino_models(_: Path) -> str:
    """The DINO models compared in v1 and v2: pools, half b, with the settings of v1."""
    rows = [[f"`{r['model']}`" + (f", {r['note']}" if r["note"] else ""), r["trained on"], r["parameters"],
             r["AP@0.3"], r["AP@0.5"] or "–", r["seconds"]] for r in read_csv("dino_models")]
    return table(["", "trained on", "parameters", "AP@0.3", "AP@0.5", "seconds per photo"], rows, left=2)


def ways(folder: Path) -> str:
    """Half a, pools, F1: the generative models without and with examples. In bold, the best way for each model."""
    done, rows = runs(folder, "a"), []
    for tag, m in MODELS.items():
        scores = [round(done[tag, way]["pool"][1]["f1"], 2) if "pool" in done.get((tag, way), {}) else None
                  for way in USUAL]
        known = [s for s in scores if s is not None]
        if known:
            rows.append([m.name, *("–" if s is None else f"**{s:.2f}**" if known[1:] and s == max(known) else f"{s:.2f}"
                                   for s in scores)])
    return table(["", *(WAYS[way] for way in USUAL)], rows)


def by_setting(done: dict, cell) -> str:
    """One row per setting, one column per class."""
    rows = [[NAMES.get(tag, tag), WAYS[way], *(cell(key, row[key][1]) if key in row else "–" for key in CLASSES)]
            for (tag, way), row in done.items()]
    return table(["", "", *TITLES], rows, left=2)


def examples(folder: Path) -> str:
    """Half a, F1: do examples help? The settings that were tested on several objects."""
    done = {setting: row for setting, row in runs(folder, "a").items() if len(row) > 1}
    best = {key: max((row[key][1]["f1"] for row in done.values() if key in row), default=0) for key in CLASSES}
    return by_setting(done, lambda key, s: f"**{s['f1']:.2f}**" if s["f1"] == best[key] else f"{s['f1']:.2f}")


def intervals(folder: Path) -> str:
    """Half a, F1 with its 95 % interval, for the same settings."""
    return by_setting({setting: row for setting, row in runs(folder, "a").items() if len(row) > 1},
                      lambda _, s: f"{s['f1']:.2f} {interval(s)}")


TABLES = {"halves": halves, "recipes": recipes, "draws": draws, "answer": answer, "final": final,
          "details": details, "tested": tested, "short": short, "ways": ways, "pools": pools,
          "examples": examples, "intervals": intervals, "judge": judge, "dino-models": dino_models}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", type=Path, default=RESULTS)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if not a.write:
        for make in TABLES.values():
            print(f"\n{getdoc(make)}\n\n{make(a.folder)}".replace("<br>", " "))
        return
    for page in (HERE / "README.md", HERE / "docs" / "RESULTS.md"):
        text = page.read_text(encoding="utf-8")
        for name, make in TABLES.items():                # between <!-- name --> and <!-- end -->
            text = re.sub(rf"(<!-- {name} -->\n)((?!<!--).*\n)*(<!-- end -->)",
                          lambda m, new=make(a.folder): f"{m[1]}{new}\n{m[3]}", text)
        page.write_text(text, encoding="utf-8")
        print(f"Tables written in {page.relative_to(HERE)}")


if __name__ == "__main__":
    main()

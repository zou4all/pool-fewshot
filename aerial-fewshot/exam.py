#!/usr/bin/env python3
"""Ask a vision-language model about every photo of an exam, and compare with the labels.

    python exam.py pool                                the final exam: half b, no example
    python exam.py pool --half a --examples dialogue   half a, where every choice was made

Answers go to outputs/. If you stop it, the same command goes on where it was. At the end it compares them with
the answers published with this project, which are in results/ and are never changed.
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from aerial.classes import CLASSES
from aerial.exams import Exam, Run
from aerial.score import f1
from aerial.vlm import MODEL, WAYS, Finder
from results import RESULTS, saved

HERE = Path(__file__).resolve().parent


def compare(exam: Exam, run: Run, published: Run) -> str:
    """The published answers on the same photos. A few photos can be much easier or harder than the whole test, so
    the score of a short test says little without this."""
    photos = [n for n in exam.photos if n in run.answers and n in published.answers]
    if not photos:
        return ""
    rows = dict(zip(photos, published.rows(exam, photos)))
    differ = [n for n, row in zip(photos, run.rows(exam, photos)) if row != rows[n]]
    whole, part = published.summary(exam), published.summary(exam, photos)
    out = [f"\nPublished answers, same {len(photos)} photos: F1 {part['f1']:.2f}, with the same result as yours on "
           f"{len(photos) - len(differ)} of them.\nOn all their {whole['photos']} photos: F1 {whole['f1']:.2f}."]
    out += ["  published, {}: {} found, {} false, {} missed".format(n, *rows[n]) for n in differ[:10]]
    if run.about.get("digest") != published.about.get("digest"):
        out.append("The published answers come from another version of this model in Ollama.")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("object", choices=CLASSES)
    p.add_argument("--half", choices=["a", "b"], default="b")
    p.add_argument("--examples", choices=WAYS, default="none", help="how examples are shown to the model")
    p.add_argument("--model", default=MODEL, help="any vision model installed in Ollama")
    p.add_argument("--limit", type=int, help="stop after this many photos")
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    a = p.parse_args()

    c = CLASSES[a.object]
    exam, finder = Exam(c.folder, a.half), Finder(c, a.model, a.examples)
    run = Run.start(a.out, {"class": c.key, "half": a.half, "model": a.model, "digest": finder.digest,
                            "examples": a.examples, "question": finder.question,
                            "date": time.strftime("%Y-%m-%d")})
    photos = exam.photos[:a.limit]
    print(f"{c.title}, half {a.half}: {len(photos)} photos, {a.model}, examples: {a.examples}", flush=True)
    if not set(photos) <= set(run.answers):
        finder.ollama.load(a.model)
    for k, name in enumerate(photos, 1):
        if name in run.answers:
            continue
        answer = finder.look(exam.data.photo(name))
        run.add({"photo": name, "boxes": [b.corners(3) for b in answer.boxes],
                 "seconds": round(answer.seconds, 2), "readable": answer.readable, "answer": answer.text})
        verdicts, missed = exam.score(name, answer.boxes)
        found, false, lost = (sum(x) for x in zip(*run.rows(exam)))
        print(f"{k:>4}/{len(photos)}  {name:<34} {verdicts.count('found')} found, {verdicts.count('false')} false, "
              f"{len(missed)} missed  {answer.seconds:.1f} s   F1 so far {f1(found, false, lost):.2f}", flush=True)

    s = run.summary(exam)
    print(f"\n{s['photos']} photos: {s['found']} found, {s['missed']} missed, {s['false']} false alarms\n"
          f"F1 {s['f1']:.2f}, 95 % interval {s['low']:.2f} to {s['high']:.2f}; "
          f"precision {s['precision']:.2f}, recall {s['recall']:.2f}; "
          f"{statistics.median(x['seconds'] for x in run.answers.values()):.1f} s per photo\n"
          f"Answers: {run.path}")
    published = saved(RESULTS, c.key, a.half).get((a.model, a.examples))
    if published and published.path.resolve() != run.path.resolve():
        print(compare(exam, run, published))


if __name__ == "__main__":
    main()

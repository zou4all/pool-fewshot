#!/usr/bin/env python3
"""The few-shot detector on DINOv3 features: five examples, no training of the network.

    python dino.py solar                       the exam on half b, as in the final table
    python dino.py solar --method prototype    the recipe of pool-fewshot v2
    python dino.py bunker --random 10          a linear classifier, with ten examples drawn at random
    python dino.py solar --half a              half a: this is where the threshold is chosen

It needs requirements-dinov3.txt, and a graphics card to be fast.
"""
from __future__ import annotations

import argparse

import numpy as np

from aerial.classes import CLASSES
from aerial.data import Box, Dataset
from aerial.dinov3 import MODEL, DINOv3, RawPixels
from aerial.fewshot import FewShot
from aerial.score import average_precision, f1, match


def best_threshold(photos: list[tuple[list, list[Box]]]) -> float:
    scores = [s for found, _ in photos for _, s in found]
    return max(np.linspace(min(scores), max(scores), 21), key=lambda t: counts(photos, t)["f1"])


def counts(photos: list[tuple[list, list[Box]]], threshold: float) -> dict:
    found = false = missed = 0
    for boxes, truth in photos:
        verdicts, lost = match([b for b, s in boxes if s >= threshold], truth)
        found, false, missed = found + verdicts.count("found"), false + verdicts.count("false"), missed + len(lost)
    return {"found": found, "false": false, "missed": missed, "f1": float(f1(found, false, missed))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("object", choices=CLASSES)
    p.add_argument("--half", choices=["a", "b"], default="b")
    p.add_argument("--method", choices=["linear", "prototype"], default="",
                   help="default: prototype for pools, linear for the other objects")
    p.add_argument("--random", type=int, default=0, metavar="N", help="learn from N examples of half a drawn at random")
    p.add_argument("--draw", type=int, default=0, help="with --random: another number, another draw")
    p.add_argument("--threshold", type=float, help="default: the one of classes.json, chosen on half a")
    p.add_argument("--model", default=MODEL,
                   help='another DINO of Hugging Face, or "raw-pixels" to see what colour alone does')
    a = p.parse_args()

    c = CLASSES[a.object]
    data = Dataset(c.folder)
    encoder = RawPixels() if a.model == "raw-pixels" else DINOv3(a.model)
    detector = FewShot.of(c, a.method, encoder, a.random, a.draw)
    print(f"{c.title}, half {a.half}, {detector.method}, {detector.examples} examples")

    names, photos = data.half(a.half), []
    for k, name in enumerate(names, 1):
        photos.append((detector.look(data.photo(name))[0], data.labels(name)))
        print(f"\r{k}/{len(names)} photos", end="", flush=True)
    print(f"\nAP@0.3 {average_precision(photos):.3f}   AP@0.5 {average_precision(photos, .5):.3f}")

    def line(what: str, threshold: float) -> None:
        s = counts(photos, threshold)
        print(f"{what}: {s['found']} found, {s['missed']} missed, {s['false']} false alarms, F1 {s['f1']:.2f}")

    line("Every box", -np.inf)
    t = a.threshold or (detector.threshold if a.model == MODEL else None)
    if a.half == "a":                  # chosen on the photos that the classifier has not learnt from
        t = best_threshold([x for n, x in zip(names, photos) if n not in getattr(detector.scorer, "seen", ())])
    if t is not None:
        line(f"Score above {t:.3f}" + (", the best threshold on half a" if a.half == "a" else ""), t)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Make every picture of the README and of docs/RESULTS.md again, from the answers saved in results/.

    python tools/figures.py

No photo is chosen by hand: the rules are in the functions below.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aerial.classes import CLASSES  # noqa: E402
from aerial.draw import picture  # noqa: E402
from results import FINAL, NAMES, RESULTS, dinov3_final, exam, first_photo, runs  # noqa: E402

IMG = HERE / "docs" / "img"


# ------------------------------------------------------------------ photos with their boxes

def cell(key: str, run, name: str, side: int = 400, half: str = "b") -> np.ndarray:
    e = exam(key, half)
    boxes = run.boxes(name)
    verdicts, missed = e.score(name, boxes)
    drawn = picture(e.data.photo(name), missed=missed, side=2 * side,
                    **{v: [b for b, x in zip(boxes, verdicts) if x == v] for v in ("found", "false")})
    return cv2.resize(drawn, (side, side), interpolation=cv2.INTER_AREA)


def sheet(cells: list[np.ndarray], cols: int, gap: int = 8) -> np.ndarray:
    (h, w), rows = cells[0].shape[:2], -(-len(cells) // cols)
    out = np.full((rows * (h + gap) - gap, cols * (w + gap) - gap, 3), 255, np.uint8)
    for i, c in enumerate(cells):
        y, x = i // cols * (h + gap), i % cols * (w + gap)
        out[y:y + h, x:x + w] = c
    return out


def named(name: str, img: np.ndarray, strip: int = 38) -> np.ndarray:
    out = cv2.copyMakeBorder(img, strip, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, name, (2, strip - 12), cv2.FONT_HERSHEY_DUPLEX, .8, (40, 40, 40), 1, cv2.LINE_AA)
    return out


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(IMG / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def photos() -> None:
    first = []
    for key, (run, _) in runs(RESULTS, "b")[FINAL].items():
        e = exam(key, "b")
        first.append(cell(key, run, first_photo(key), 480))
        # the first photos of the exam, which is in random order
        save(key, sheet([cell(key, run, n) for n in [n for n in e.photos if e.truth(n)][:6]], 3))
        # the photos with the most mistakes
        wrong = dict(zip(e.photos, (false + missed for _, false, missed in run.rows(e))))
        save(f"{key}-mistakes", sheet([cell(key, run, n) for n in sorted(e.photos, key=lambda n: -wrong[n])[:6]], 3))
    save("one-of-each", sheet(first, 2))


def every_model() -> None:
    """The photo of half a with the most pools, seen by every model that was tested: each one with the examples that it
    needs, or none."""
    e = exam("pool", "a")
    name = max(e.photos, key=lambda n: len(e.truth(n)))
    save("every-model", sheet([named(NAMES.get(tag, tag), cell("pool", done["pool"][0], name, half="a"))
                               for (tag, way), done in runs(RESULTS, "a").items()
                               if "pool" in done and way in ("none", "five")], 3))


def nothing_here() -> None:
    """Qwen3.5 4B on empty photos, without any example and after four solved photos: the first four photos of half a,
    in the order of the test, where the examples removed its box."""
    e, done = exam("pool", "a"), runs(RESULTS, "a")
    if ("qwen3.5:4b-q4_K_M", "dialogue") not in done:
        return
    both = [done["qwen3.5:4b-q4_K_M", way]["pool"][0] for way in ("none", "dialogue")]
    before, after = ({n: run.rows(e, [n])[0][1] for n in e.photos if not e.truth(n)} for run in both)
    cured = [n for n in before if before[n] and not after[n]][:4]
    if cured:
        save("nothing-here", sheet([cell("pool", run, n, half="a") for run in both for n in cured], len(cured)))


# ------------------------------------------------------------------ chart

THEMES = {"light": {"page": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
                    "vlm": "#257de0", "dino": "#f47230"},
          "dark": {"page": "#0d1117", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#262b33", "axis": "#474747",
                   "vlm": "#338ced", "dino": "#e76624"}}
WIDTH, LEFT, RIGHT, TOP, ROW, BAR = 600, 1, 48, 84, 68, 15


def chart(t: dict) -> str:
    """F1 of both methods on the final exam."""
    done = runs(RESULTS, "b")[FINAL]
    full = WIDTH - LEFT - RIGHT
    height = TOP + ROW * len(done) + 26
    out = []

    def text(x, y, s, size=14, colour="ink", weight=400, anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{t[colour]}" '
                   f'text-anchor="{anchor}">{s}</text>')

    def bar(y, value, colour):
        w = full * value
        out.append(f'<path d="M{LEFT} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4h{4 - w:.1f}z" '
                   f'fill="{t[colour]}"/>')

    text(LEFT, 17, "F1 on the final exam", 17, weight=600)
    text(LEFT, 37, "1 = every object found, no false alarm. Thin line: 95 % interval.", 13, "soft")
    for x, colour, name in ((LEFT, "vlm", "Qwen3-VL 4B, no example"), (LEFT + 210, "dino", "DINOv3, five examples")):
        out.append(f'<rect x="{x}" y="50" width="12" height="12" rx="3" fill="{t[colour]}"/>')
        text(x + 18, 61, name, 13, "soft")
    bottom = TOP + ROW * len(done) - 8
    for v in (0, .25, .5, .75, 1):
        x = LEFT + full * v
        out.append(f'<path d="M{x:.1f} {TOP}V{bottom}" stroke="{t["grid" if v else "axis"]}"/>')
        text(x, bottom + 18, f"{v:g}", 12, "soft", anchor="middle" if v else "start")
    for i, (key, (_, s)) in enumerate(done.items()):
        y, d = TOP + ROW * i, dinov3_final(key)
        text(LEFT + 6, y + 14, CLASSES[key].title, 14, weight=600)
        y += 21
        bar(y, s["f1"], "vlm")
        x0, x1, mid = LEFT + full * s["low"], LEFT + full * s["high"], y + BAR / 2
        out.append(f'<path d="M{x0:.1f} {mid}H{x1:.1f}M{x0:.1f} {mid - 4}v8M{x1:.1f} {mid - 4}v8" stroke="{t["ink"]}" '
                   'stroke-width="1.5" fill="none"/>')
        text(x1 + 7, y + 12.5, f"{s['f1']:.2f}", 14, weight=600)
        if d:
            bar(y + BAR + 2, d["f1"], "dino")
            text(LEFT + full * d["f1"] + 7, y + BAR + 14.5, f"{d['f1']:.2f}")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
            'role="img" aria-label="F1 of Qwen3-VL and DINOv3 on the final exam" '
            'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">\n'
            f'<rect width="{WIDTH}" height="{height}" fill="{t["page"]}"/>\n' + "\n".join(out) + "\n</svg>\n")


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (IMG / f"results-{name}.svg").write_text(chart(theme), encoding="utf-8")
    photos()
    every_model()
    nothing_here()
    print(f"Pictures written in {IMG.relative_to(HERE)}")


if __name__ == "__main__":
    main()

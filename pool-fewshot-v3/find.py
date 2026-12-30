#!/usr/bin/env python3
"""Find objects on your own aerial photos.

    python find.py pool garden.jpg                    one photo, several, or a folder
    python find.py tennis --at 43.6047,3.8806         no photo? give a place in France

It writes the photos with their boxes, and boxes.csv, in outputs/found/.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from aerial import ign
from aerial.classes import CLASSES
from aerial.data import read_photo
from aerial.draw import picture
from aerial.vlm import MODEL, WAYS, Finder

HERE = Path(__file__).resolve().parent
KINDS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def photo_files(paths: list[Path]) -> list[Path]:
    return [f for path in paths for f in (sorted(path.iterdir()) if path.is_dir() else [path])
            if f.suffix.lower() in KINDS]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("object", choices=CLASSES)
    p.add_argument("photos", nargs="*", type=Path, help="photos or folders, best at about 20 cm per pixel")
    p.add_argument("--at", metavar="LAT,LON", help="download the photo of this place from IGN (France only)")
    p.add_argument("--size", type=float, default=200, help="with --at: side of the photo, in metres")
    p.add_argument("--examples", choices=WAYS, default="none", help="how examples are shown to the model")
    p.add_argument("--model", default=MODEL, help="any vision model installed in Ollama")
    p.add_argument("--out", type=Path, default=HERE / "outputs" / "found")
    a = p.parse_args()

    todo = [(f.stem, lambda f=f: (read_photo(f), None, None)) for f in photo_files(a.photos)]
    if a.at:
        lat, lon = (float(v) for v in a.at.split(","))
        todo.append((f"{a.object}_{lat:.5f}_{lon:.5f}", lambda: ign.photo_at(lat, lon, a.size)))
    if not todo:
        p.error("give a photo, a folder, or --at LAT,LON")

    c = CLASSES[a.object]
    finder = Finder(c, a.model, a.examples)
    finder.ollama.load(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "boxes.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["photo", "x1", "y1", "x2", "y2", "lat", "lon"])
        for name, load in todo:
            photo, x0, y0 = load()
            boxes, seconds = finder.search(photo)
            for b in boxes:
                place = ign.to_degrees(x0 + (b.x1 + b.x2) / 2, y0 + (b.y1 + b.y2) / 2) if x0 is not None else ()
                table.writerow([name, *b.corners(), *([f"{v:.6f}" for v in place] or ["", ""])])
            out = a.out / f"{name}.jpg"
            cv2.imwrite(str(out), picture(photo, found=boxes))
            print(f"{name}: {len(boxes)} {c.one if len(boxes) == 1 else c.many} ({seconds:.1f} s)  {out}")


if __name__ == "__main__":
    main()

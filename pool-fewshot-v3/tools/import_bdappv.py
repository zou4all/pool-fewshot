#!/usr/bin/env python3
"""Photos and labels of solar panels, from the BDAPPV dataset. This is how data/solar was made.

    pip install remotezip
    python tools/import_bdappv.py                          reads only the photos it needs, about 200 MB
    python tools/import_bdappv.py --zip bdappv.zip         the whole file (8.2 GB), already downloaded

Kasmi et al., "A crowdsourced dataset of aerial images with annotated solar photovoltaic arrays and
installation metadata", Scientific Data 10, 59 (2023), https://doi.org/10.1038/s41597-023-01951-4.
Only the IGN photos are used: 400 x 400 pixels, 20 cm per pixel, like the photos of the other classes.

An outline drawn by the volunteers becomes one box per group of panels that touch each other. Photos
on which nobody drew a panel are kept without a label file.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aerial.data import Box, write_labels  # noqa: E402

URL = "https://zenodo.org/records/7358126/files/bdappv.zip?download=1"


def open_zip(path: Path | None) -> zipfile.ZipFile:
    if path:
        return zipfile.ZipFile(path.expanduser())
    try:
        from remotezip import RemoteZip
    except ImportError:
        raise SystemExit("pip install remotezip, or download the file and give it with --zip") from None
    return RemoteZip(URL, timeout=120)


def files_of(names: list[str], folder: str) -> dict[str, str]:
    """{name of the photo: path in the zip} for bdappv/ign/<folder>/."""
    paths = [PurePosixPath(n) for n in names if n.lower().endswith(".png")]
    return {p.stem: str(p) for p in paths if p.parts[-3:-1] == ("ign", folder)}


def read(z: zipfile.ZipFile, name: str) -> np.ndarray:
    for wait in (10, 30, 90, None):
        try:
            return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
        except OSError:                               # the server asks to slow down
            if wait is None:
                raise
            print(f"No answer, next try in {wait} s")
            time.sleep(wait)


def boxes_of(mask: np.ndarray, near: int = 3, least: int = 20) -> list[Box]:
    """One box per group of panels. Rows less than `near` pixels apart are one group; a group of fewer than
    `least` pixels is dropped."""
    m = ((mask.max(axis=2) if mask.ndim == 3 else mask) > 0).astype(np.uint8)
    n, group = cv2.connectedComponents(cv2.dilate(m, np.ones((2 * near + 1,) * 2, np.uint8)), connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero((group == i) & (m > 0))
        if len(xs) >= least:
            out.append(Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", type=Path)
    p.add_argument("--with-panels", type=int, default=400)
    p.add_argument("--without", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=HERE / "data" / "solar")
    a = p.parse_args()

    if (a.out / "tiles").exists():
        raise SystemExit(f"{a.out} already holds photos")
    for sub in ("tiles", "labels"):
        (a.out / sub).mkdir(parents=True)
    z = open_zip(a.zip)
    photos, masks = files_of(z.namelist(), "img"), files_of(z.namelist(), "mask")
    rng = random.Random(a.seed)
    drawn = rng.sample(sorted(n for n in photos if n in masks), a.with_panels) \
        + rng.sample(sorted(n for n in photos if n not in masks), a.without)
    tiles = objects = 0
    for name in drawn:
        photo = read(z, photos[name])
        photo = cv2.cvtColor(photo, cv2.COLOR_BGRA2BGR) if photo.ndim == 3 and photo.shape[2] == 4 else photo
        boxes = boxes_of(read(z, masks[name])) if name in masks else []
        if name in masks and not boxes:
            continue                                  # only specks: neither with nor without panels
        # No "_" in the name: it would be read as the place of a tile on a larger photo
        clean = "solar-" + re.sub(r"[^A-Za-z0-9-]+", "-", name).strip("-")
        cv2.imwrite(str(a.out / "tiles" / f"{clean}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if boxes:
            write_labels(a.out / "labels" / f"{clean}.txt", boxes, photo.shape[1], photo.shape[0])
        tiles, objects = tiles + 1, objects + len(boxes)
    print(f"{tiles} photos with {objects} groups of panels in {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Photos and labels for a new class, from OpenStreetMap and IGN (France only).

    python tools/osm_labels.py tennis --area Montpellier --tag leisure=pitch --tag sport=tennis
    python tools/osm_labels.py bunker --bbox 43.4,3.6,43.8,4.2 --tag golf=bunker

This is how data/tennis and data/bunker were made:

  1. ask OpenStreetMap for every object with these tags
  2. group the ones that are close together in places, and draw places at random
  3. download the photo of each place, cut it in tiles of 512 pixels, and turn the outlines into boxes

One place never ends up in both halves of the data. Tiles without any object are kept, without a label
file: they show the false alarms.

OpenStreetMap is not the truth. Some objects are not on the map, some outlines are a few metres off,
some hold several objects. Look at the tiles, starting with the ones listed in to_check.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aerial import ign  # noqa: E402
from aerial.data import Box, write_labels  # noqa: E402

OVERPASS = "https://overpass-api.de/api/interpreter"
METRES = 111_320.0                     # in one degree of latitude
TILE, OVERLAP = 512, 64


@dataclass
class Thing:
    """One object of the map: its outline, in degrees."""
    outline: list[tuple[float, float]]

    def __post_init__(self) -> None:
        lats, lons = zip(*self.outline)
        self.lat, self.lon = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
        k = math.cos(math.radians(self.lat))
        xy = [((lon - self.lon) * METRES * k, (lat - self.lat) * METRES) for lat, lon in self.outline]
        self.area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]))) / 2
        self.size = max(max(x for x, _ in xy) - min(x for x, _ in xy), max(y for _, y in xy) - min(y for _, y in xy))


# ------------------------------------------------------------------ the map

def ask_map(tags: list[str], area: str | None, bbox: str | None) -> dict:
    kept = "".join('["{}"="{}"]'.format(*t.split("=", 1)) for t in tags)
    where = f"({bbox})" if bbox else "(area.a)"
    head = "" if bbox else f'area["name"="{area}"]["admin_level"="8"]->.a;\n'
    query = f"[out:json][timeout:120];\n{head}(way{kept}{where};relation{kept}{where};);\nout geom;"
    r = requests.post(OVERPASS, data={"data": query}, timeout=180,
                      headers={"User-Agent": "aerial-fewshot/1.0 (student project)"})
    if r.status_code != 200:
        raise SystemExit(f"OpenStreetMap answered {r.status_code}. Wait a minute and try again.")
    return r.json()


def things(answer: dict) -> list[Thing]:
    out = []
    for e in answer["elements"]:
        parts = [e] if e["type"] == "way" else [m for m in e.get("members", []) if m.get("role", "") in ("outer", "")]
        outline = [(p["lat"], p["lon"]) for part in parts for p in part.get("geometry") or []]
        if len(outline) >= 3:
            out.append(Thing(outline))
    return out


# ------------------------------------------------------------------ places

def around(group: list[Thing], metres: float) -> tuple[float, float, float, float]:
    """(south, west, north, east) of a group, with a margin."""
    lats, lons = zip(*(p for t in group for p in t.outline))
    south, north = min(lats), max(lats)
    dy, dx = metres / METRES, metres / (METRES * math.cos(math.radians((south + north) / 2)))
    return south - dy, min(lons) - dx, north + dy, max(lons) + dx


def make_places(all_things: list[Thing], near: float, margin: float) -> list[list[Thing]]:
    """Objects closer than `near` metres are in the same place. Places whose photos could share a pixel
    are one place: the same object must never be in both halves."""
    k = METRES * math.cos(math.radians(all_things[0].lat))
    group = list(range(len(all_things)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i, a in enumerate(all_things):
        for j, b in enumerate(all_things[i + 1:], i + 1):
            if math.hypot((a.lon - b.lon) * k, (a.lat - b.lat) * METRES) <= near:
                group[root(i)] = root(j)
    by_root: dict[int, list[Thing]] = {}
    for i, t in enumerate(all_things):
        by_root.setdefault(root(i), []).append(t)
    places = list(by_root.values())

    def touching() -> tuple[int, int] | None:
        boxes = [around(p, margin) for p in places]
        for i, a in enumerate(boxes):
            for j, b in enumerate(boxes[i + 1:], i + 1):
                if not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]):
                    return i, j
        return None

    while pair := touching():
        i, j = pair
        places[i] = places[i] + places.pop(j)
    return places


def draw_places(places: list[list[Thing]], objects: int, least: int, most: int, seed: int) -> list[list[Thing]]:
    order, out = list(places), []
    random.Random(seed).shuffle(order)
    for p in order[:most]:
        if len(out) >= least and sum(map(len, out)) >= objects:
            break
        out.append(p)
    return out


# ------------------------------------------------------------------ photos and labels

def cut(photo: np.ndarray):
    """Overlapping tiles: (tile, x, y of its corner)."""
    h, w = photo.shape[:2]
    for y in range(0, max(1, h - OVERLAP), TILE - OVERLAP):
        for x in range(0, max(1, w - OVERLAP), TILE - OVERLAP):
            x0, y0 = min(x, max(0, w - TILE)), min(y, max(0, h - TILE))
            tile = photo[y0:y0 + TILE, x0:x0 + TILE]
            if tile.shape[:2] != (TILE, TILE):
                tile = cv2.copyMakeBorder(tile, 0, TILE - tile.shape[0], 0, TILE - tile.shape[1],
                                          cv2.BORDER_CONSTANT)
            yield tile, x0, y0


def make_tiles(name: str, place: list[Thing], everything: list[Thing], margin: float, folder: Path) -> dict:
    """One place: download, cut, label. An object cut by the edge of a tile is labelled when 30 % of it
    shows. A tile that shows less than that, and nothing else, is not kept."""
    south, west, north, east = around(place, margin)
    (x0, y0), (x1, y1) = ign.to_pixels(north, west), ign.to_pixels(south, east)
    photo, cx, cy = ign.photo_of(x0, y0, x1, y1)
    n = {"tiles": 0, "empty": 0, "boxes": 0, "check": []}
    if photo.mean() < 8:
        print(f"  {name}: IGN has no photo here")
        return n
    median = float(np.median([t.area for t in everything]))
    objects = []
    for t in everything:                 # all of them: the photo is wider than the place
        xs, ys = zip(*(ign.to_pixels(lat, lon) for lat, lon in t.outline))
        objects.append((t, Box(min(xs) - cx, min(ys) - cy, max(xs) - cx, max(ys) - cy)))
    for tile, ox, oy in cut(photo):
        kept, scraps = [], 0
        for t, b in objects:
            b = Box(b.x1 - ox, b.y1 - oy, b.x2 - ox, b.y2 - oy)
            seen = b.clip(TILE, TILE)
            if not seen.area:
                continue
            if seen.area >= 0.3 * b.area and min(seen.w, seen.h) >= 8:
                kept.append(seen)
                if not 0.4 <= t.area / median <= 1.8:
                    n["check"].append([f"{name}_{ox}_{oy}", f"outline {t.area / median:.1f} times the usual area"])
            else:
                scraps += 1
        if tile.mean() < 8 or (scraps and not kept):
            continue
        cv2.imwrite(str(folder / "tiles" / f"{name}_{ox}_{oy}.jpg"), tile)
        n["tiles"] += 1
        n["boxes"] += len(kept)
        n["empty"] += not kept
        if kept:
            write_labels(folder / "labels" / f"{name}_{ox}_{oy}.txt", kept, TILE, TILE)
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="name of the class: the photos go to data/<name>")
    p.add_argument("--tag", action="append", required=True, metavar="KEY=VALUE", help="see wiki.openstreetmap.org")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--area", help="a French commune, with its accents")
    where.add_argument("--bbox", help="south,west,north,east in degrees")
    p.add_argument("--objects", type=int, default=120, help="stop drawing places after this many objects")
    p.add_argument("--places", type=int, nargs=2, default=[6, 30], metavar=("LEAST", "MOST"))
    p.add_argument("--near", type=float, default=120, help="metres under which two objects are in one place")
    p.add_argument("--margin", type=float, default=80, help="metres of photo around each place")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    folder = HERE / "data" / a.name
    if (folder / "tiles").exists():
        raise SystemExit(f"{folder} already holds photos")
    found = things(ask_map(a.tag, a.area, a.bbox))
    if not found:
        raise SystemExit("Nothing on the map with these tags. Check them, and the exact name of the commune.")
    square = ign.SQUARE * ign.resolution(float(np.median([t.lat for t in found])))
    places = draw_places(make_places(found, a.near, a.margin + square), a.objects, *a.places, a.seed)
    print(f"{len(found)} objects on the map; {len(places)} places drawn, with {sum(map(len, places))} objects")

    for sub in ("tiles", "labels"):
        (folder / sub).mkdir(parents=True)
    to_check = []
    town = re.sub(r"[^a-z0-9]+", "-", (a.area or "bbox").lower()).strip("-")
    for i, place in enumerate(places):
        name = f"{a.name}-{town}-{i:02d}_t"
        n = make_tiles(name, place, found, a.margin, folder)
        to_check += n["check"]
        print(f"  {name[:-2]}: {n['tiles']} tiles, {n['boxes']} boxes, {n['empty']} tiles without object")
    with (folder / "to_check.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["photo", "why"], *to_check])
    print(f"Usual size: {np.median([t.size for p in places for t in p]):.1f} m. Now look at the tiles in {folder}, "
          "then add the class to classes.json.")


if __name__ == "__main__":
    main()

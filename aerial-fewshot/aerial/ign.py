"""Aerial photos of France, 20 cm per pixel, from the public service of IGN (no key needed).

Photos: IGN, BD ORTHO, Licence Ouverte 2.0. Say so on any picture you publish."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
import requests

ZOOM = 19                              # about 0.21 m per pixel in the south of France
SQUARE = 256                           # the service gives squares of 256 pixels
URL = ("https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0"
       "&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&FORMAT=image/jpeg"
       "&TILEMATRIXSET=PM&TILEMATRIX={zoom}&TILEROW={row}&TILECOL={col}")


def resolution(lat: float, zoom: int = ZOOM) -> float:
    """Metres per pixel."""
    return 156543.033928041 * math.cos(math.radians(lat)) / 2 ** zoom


def to_pixels(lat: float, lon: float, zoom: int = ZOOM) -> tuple[float, float]:
    """Place on the map, in pixels from its north west corner."""
    n = SQUARE * 2.0 ** zoom
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def to_degrees(x: float, y: float, zoom: int = ZOOM) -> tuple[float, float]:
    n = SQUARE * 2.0 ** zoom
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180


def fetch_square(col: int, row: int, zoom: int, http: requests.Session) -> np.ndarray:
    for wait in (2, 5, None):
        try:
            r = http.get(URL.format(zoom=zoom, row=row, col=col), timeout=30)
            r.raise_for_status()
            time.sleep(0.1)            # a public service: stay polite
            return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        except requests.RequestException as e:
            if wait is None:
                raise SystemExit(f"IGN does not answer: {e}") from e
            time.sleep(wait)


def photo_of(x0: float, y0: float, x1: float, y1: float, zoom: int = ZOOM) -> tuple[np.ndarray, int, int]:
    """The squares that cover an area, in one photo. -> (photo, x and y of its corner on the map)"""
    cols = range(int(x0 // SQUARE), int(x1 // SQUARE) + 1)
    rows = range(int(y0 // SQUARE), int(y1 // SQUARE) + 1)
    http = requests.Session()
    http.headers["User-Agent"] = "aerial-fewshot/1.0 (student project)"
    photo = np.vstack([np.hstack([fetch_square(c, r, zoom, http) for c in cols]) for r in rows])
    return photo, cols[0] * SQUARE, rows[0] * SQUARE


def photo_at(lat: float, lon: float, metres: float) -> tuple[np.ndarray, float, float]:
    """A square photo around a place."""
    x, y = to_pixels(lat, lon)
    side = round(metres / resolution(lat))
    x0, y0 = round(x - side / 2), round(y - side / 2)
    photo, cx, cy = photo_of(x0, y0, x0 + side - 1, y0 + side - 1)
    return photo[y0 - cy:y0 - cy + side, x0 - cx:x0 - cx + side], x0, y0

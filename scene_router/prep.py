"""One preparation for every photo, so that the size and the compression of its source do not give the class away.

A photo is scaled to 256 pixels on its short side (area averaging when it shrinks), the centre 256 by 256 is cut, and
unless the photo is already a small file of that kind it goes through JPEG at quality 75 and back. The network sees
that picture scaled to 224 pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

CANVAS = 256
INPUT = 224
JPEG_QUALITY = 75
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def centre_square(rgb: np.ndarray, size: int = CANVAS) -> np.ndarray:
    """Scale so that the short side is `size`, then cut the centre `size` by `size`."""
    h, w = rgb.shape[:2]
    k = size / min(h, w)
    nh, nw = max(size, round(h * k)), max(size, round(w * k))
    if (nh, nw) != (h, w):
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    y, x = (nh - size) // 2, (nw - size) // 2
    return np.ascontiguousarray(rgb[y:y + size, x:x + size])


def jpeg_round_trip(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def prepare(rgb: np.ndarray, already_small_jpeg: bool = False) -> np.ndarray:
    """Any photo (uint8, height by width by 3, RGB) to the 256 by 256 picture that is stored and tested."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an RGB uint8 photo")
    square = centre_square(rgb)
    return square if already_small_jpeg else jpeg_round_trip(square)


def to_input(square: np.ndarray) -> np.ndarray:
    """The 256 by 256 picture to the network input: 1 by 3 by 224 by 224, float32, normalised."""
    small = cv2.resize(square, (INPUT, INPUT), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

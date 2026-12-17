"""Drawn pictures and a stand-in model for the tests."""
from __future__ import annotations

import numpy as np


def room(h: int = 300, w: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 190, np.uint8)
    img[: h // 2] = (225, 215, 200)
    img[:, w // 2 - 3: w // 2 + 3] = (90, 70, 50)
    img += rng.integers(0, 6, img.shape, dtype=np.uint8)
    return img


def noise(h: int = 300, w: int = 400, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)

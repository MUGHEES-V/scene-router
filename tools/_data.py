"""Reading the caches made by tools/build_cache.py, and batches for training."""
from __future__ import annotations

import json
import threading
import queue
from pathlib import Path

import numpy as np
import torch

from scene_router import prep


class Set:
    """One cache: `images` (N by 256 by 256 by 3 uint8, memory-mapped) and `meta` (a list of dicts)."""

    def __init__(self, folder: str | Path, name: str):
        self.name = name
        self.images = np.load(Path(folder) / f"{name}.npy", mmap_mode="r")
        self.meta = json.loads((Path(folder) / f"{name}.json").read_text())
        if len(self.meta) != len(self.images):
            raise ValueError(f"{name}: {len(self.meta)} entries for {len(self.images)} pictures")
        self.labels = np.array([m["label"] for m in self.meta])

    def __len__(self) -> int:
        return len(self.meta)

    def subset(self, source: str | None = None, label: int | None = None) -> np.ndarray:
        idx = [i for i, m in enumerate(self.meta) if (source is None or m["source"] == source) and (label is None or m["label"] == label)]
        return np.array(idx, dtype=np.int64)

    def inputs(self, idx: np.ndarray) -> np.ndarray:
        """The network inputs (n by 3 by 224 by 224, float32) of pictures `idx`, exactly as at test time."""
        return np.concatenate([prep.to_input(np.asarray(self.images[i])) for i in idx])


def batches(images: np.ndarray, labels: np.ndarray, size: int, seed: int, start: int = 0, depth: int = 4):
    """Endless batches (uint8 n by 256 by 256 by 3, labels) from a seeded shuffling, read by a thread so that the GPU does not wait.
    `start` skips that many batches, to resume."""
    q: queue.Queue = queue.Queue(depth)

    def run():
        rng = np.random.default_rng(seed)
        n, step = len(labels), 0
        while True:
            order = rng.permutation(n)
            for k in range(0, n - size + 1, size):
                if step >= start:
                    idx = np.sort(order[k:k + size])
                    q.put((torch.from_numpy(np.ascontiguousarray(images[idx])), torch.from_numpy(labels[idx])))
                step += 1

    threading.Thread(target=run, daemon=True).start()
    while True:
        yield q.get()


def gpu_augment(x: torch.Tensor, generator: torch.Generator | None = None, out: int = prep.INPUT) -> torch.Tensor:
    """uint8 batch (n by 256 by 256 by 3, on the GPU) to a normalised float batch (n by 3 by 224 by 224): random crop of
    a half to the whole picture, mirror, mild brightness and contrast change."""
    n = x.shape[0]
    dev = x.device
    x = x.permute(0, 3, 1, 2).float() / 255.0
    area = torch.empty(n, device=dev).uniform_(0.5, 1.0, generator=generator)
    f = area.sqrt()
    tx = (torch.rand(n, device=dev, generator=generator) * 2 - 1) * (1 - f)
    ty = (torch.rand(n, device=dev, generator=generator) * 2 - 1) * (1 - f)
    flip = (torch.rand(n, device=dev, generator=generator) < 0.5).float() * 2 - 1
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = f * flip
    theta[:, 1, 1] = f
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = torch.nn.functional.affine_grid(theta, (n, 3, out, out), align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2, generator=generator)
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.1, 0.1, generator=generator)
    x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
    mean = torch.tensor(prep.MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(prep.STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std

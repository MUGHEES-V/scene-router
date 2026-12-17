"""The "not sure" rule: decline a photo when the largest class probability is below a threshold."""
from __future__ import annotations

import numpy as np

STEP = 0.01
FALLBACK = 0.99


def choose(probabilities: np.ndarray, labels: np.ndarray, target: float = 0.98) -> dict:
    """The lowest threshold, in steps of 0.01 from 0.00 to 0.99, at which the accuracy on the photos that are kept is at least `target`.
    If none reaches it the threshold is 0.99 (and `reached` is False). `probabilities` is n by classes."""
    p = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels)
    conf, guess = p.max(1), p.argmax(1)
    right = guess == labels
    best = None
    for t in np.arange(0.0, FALLBACK + 1e-9, STEP):
        keep = conf >= t
        if keep.sum() and right[keep].mean() >= target:
            best = round(float(t), 2)
            break
    if best is None:
        best, reached = FALLBACK, False
    else:
        reached = True
    keep = conf >= best
    return {"threshold": best, "reached": reached, "target": target,
            "declined": float(1 - keep.mean()), "accuracy_on_kept": float(right[keep].mean()) if keep.any() else None}


def apply(probabilities: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(guess, declined) for each photo."""
    p = np.asarray(probabilities, dtype=float)
    return p.argmax(1), p.max(1) < threshold

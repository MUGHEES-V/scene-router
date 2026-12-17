"""Run the exported student with ONNX Runtime on the processor."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CLASSES
from .prep import prepare, to_input

NOT_SURE = "not sure"


@dataclass
class Reading:
    label: str                 # one of CLASSES, or "not sure" when the answer is declined
    best: str                  # the most likely class, whether or not it is declined
    probabilities: dict
    confidence: float          # largest probability
    declined: bool


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Router:
    """`Router("student.onnx")`. The threshold below which an answer is declined is read from the `.json` file beside the
    model (key `threshold`) unless given."""

    def __init__(self, path: str | Path, threshold: float | None = None, threads: int | None = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        info = Path(path).with_suffix(".json")
        if threshold is None and info.exists():
            threshold = json.loads(info.read_text()).get("threshold")
        self.threshold = 0.0 if threshold is None else float(threshold)

    def logits(self, rgb: np.ndarray, already_prepared: bool = False) -> np.ndarray:
        square = rgb if already_prepared else prepare(rgb)
        return self.session.run(None, {self.input_name: to_input(square)})[0][0]

    def read(self, rgb: np.ndarray, already_prepared: bool = False) -> Reading:
        p = softmax(self.logits(rgb, already_prepared))
        k = int(p.argmax())
        declined = bool(p[k] < self.threshold)
        return Reading(NOT_SURE if declined else CLASSES[k], CLASSES[k], {c: float(v) for c, v in zip(CLASSES, p)}, float(p[k]), declined)

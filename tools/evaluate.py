"""The held-out run. It writes results/heldout.json once and refuses to run again.

    python D:/.../gpu_run.py --name scene-router-eval -- python tools/evaluate.py --cache CACHE --run RUN --models MODELS

`--part tune` runs the same code on the tuning photos and writes results/rehearsal.json (it can be repeated).
Every model gives class probabilities for every photo of every set; tools/tables.py makes all figures from the file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _data  # noqa: E402
import _models  # noqa: E402
from scene_router.stats import Softmax  # noqa: E402

HELD_OUT = Path("results/heldout.json")
REHEARSAL = Path("results/rehearsal.json")


def statistic_model(cache: str, train_labels: np.ndarray) -> Softmax:
    train = _data.Set(cache, "train")
    return Softmax().fit(_models.picture_stats(train), train.labels)


def run(cache: str, run_dir: Path, models: Path, names: list[str]) -> dict:
    """Probabilities of every model for every photo of the given sets."""
    train_labels = _data.Set(cache, "train").labels
    b2 = statistic_model(cache, train_labels)
    out: dict = {"sets": {}, "models": {}}
    for name in names:
        data = _data.Set(cache, name)
        t0 = time.time()
        probs = {
            "b0_majority": _models.majority_probs(len(data), train_labels),
            "b1_clip": _models.clip_probs(data),
            "b2_statistics": b2.predict_proba(_models.picture_stats(data)),
            "teacher": _models.teacher_probs(str(run_dir / "teacher_head.pt"), data),
            "s0": _models.onnx_probs(str(models / "s0.onnx"), data),
            "s1": _models.onnx_probs(str(models / "s1.onnx"), data),
        }
        out["sets"][name] = {
            "labels": data.labels.tolist(), "source": [m["source"] for m in data.meta], "id": [m["id"] for m in data.meta],
            "extra": {k: [m.get(k) for m in data.meta] for k in ("pitch", "altitude", "category", "px_width", "px_height") if any(k in m for m in data.meta)},
            "probabilities": {k: np.round(v, 5).tolist() for k, v in probs.items()},
        }
        print(name, len(data), "photos", round(time.time() - t0), "s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True, help="folder with teacher_head.pt")
    ap.add_argument("--models", required=True, help="folder with s0.onnx and s1.onnx")
    ap.add_argument("--part", choices=["test", "tune"], default="test")
    args = ap.parse_args()
    target = HELD_OUT if args.part == "test" else REHEARSAL
    if args.part == "test" and target.exists():
        print(f"{target} exists: the held-out run is made once. Nothing was run.", file=sys.stderr)
        return 3
    names = ["same", "sun", "mit", "scan"] if args.part == "test" else ["tune"]
    result = run(args.cache, Path(args.run), Path(args.models), names)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result) + "\n")
    print("wrote", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

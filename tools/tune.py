"""Choose the not-sure threshold on the tuning photos and report every model's tuning accuracy.

    python tools/tune.py --cache CACHE --run RUN --models MODELS

Writes results/tuning.json. Only the tuning photos are used (the teacher's weight decay was chosen in train_teacher.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _data  # noqa: E402
import _models  # noqa: E402
from scene_router import threshold  # noqa: E402
from scene_router.stats import Softmax  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="results/tuning.json")
    args = ap.parse_args()
    train, tune = _data.Set(args.cache, "train"), _data.Set(args.cache, "tune")
    y = tune.labels
    probs = {
        "b0_majority": _models.majority_probs(len(tune), train.labels),
        "b1_clip": _models.clip_probs(tune),
        "b2_statistics": Softmax().fit(_models.picture_stats(train), train.labels).predict_proba(_models.picture_stats(tune)),
        "teacher": _models.teacher_probs(str(Path(args.run) / "teacher_head.pt"), tune),
        "s0": _models.onnx_probs(str(Path(args.models) / "s0.onnx"), tune),
        "s1": _models.onnx_probs(str(Path(args.models) / "s1.onnx"), tune),
    }
    acc = {k: {"accuracy": float((v.argmax(1) == y).mean()), "photos": int(len(y)),
               "recall": {c: float((v.argmax(1)[y == i] == i).mean()) for i, c in enumerate(("inside", "outside", "drone"))}} for k, v in probs.items()}
    chosen = {k: threshold.choose(probs[k], y) for k in ("s1", "s0", "teacher")}
    out = {"tuning_photos": int(len(y)), "accuracy": acc, "threshold": chosen, "used": "s1"}
    info = Path(args.models) / "s1.json"          # the exported student carries its threshold, which the command line reads
    meta = json.loads(info.read_text()) if info.exists() else {}
    meta["threshold"] = chosen["s1"]["threshold"]
    info.write_text(json.dumps(meta, indent=1) + "\n")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: round(v["accuracy"], 4) for k, v in acc.items()}), chosen["s1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

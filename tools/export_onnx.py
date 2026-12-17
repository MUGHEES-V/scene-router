"""Export a trained network to ONNX, check ONNX Runtime against PyTorch, and time it on the processor.

    python tools/export_onnx.py --kind student --weights RUN/s1/student.pt --out s1.onnx
    python tools/export_onnx.py --kind teacher --head RUN/teacher_head.pt --out teacher.onnx

Writes the .onnx file and a .json beside it with the size, the time and the largest difference of the softmax.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scene_router.nets import Student, Teacher  # noqa: E402


def export(model: torch.nn.Module, path: Path) -> None:
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, x, str(path), input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})


def check(model: torch.nn.Module, path: Path, runs: int = 30) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        x = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(x)), 1).numpy()
        got = sess.run(None, {"image": x})[0]
        got = np.exp(got - got.max(1, keepdims=True))
        got /= got.sum(1, keepdims=True)
        worst = max(worst, float(np.abs(ref - got).max()))
    x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    sess.run(None, {"image": x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {"image": x})
        times.append(time.perf_counter() - t)
    return {"megabytes": round(path.stat().st_size / 1e6, 2), "seconds_median": round(statistics.median(times), 6), "runs": runs,
            "largest_softmax_difference_from_pytorch": worst}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=["student", "teacher"], required=True)
    ap.add_argument("--weights")
    ap.add_argument("--head")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="not-sure threshold to write into the .json file")
    args = ap.parse_args()
    out = Path(args.out)
    if args.kind == "student":
        model = Student(pretrained=False)
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    else:
        model = Teacher(Teacher.load_backbone())
        saved = torch.load(args.head, map_location="cpu")
        model.mean.copy_(saved["mean"])
        model.scale.copy_(saved["scale"])
        model.head.load_state_dict(saved["head"])
    model.eval()
    export(model, out)
    info = check(model, out)
    if args.threshold is not None:
        info["threshold"] = args.threshold
    info["processor"] = __import__("platform").processor()
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

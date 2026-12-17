"""Command line: `scene-router photo.jpg ... --model student.onnx`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scene-router", description="Say whether a photo was taken inside, outside at ground level, or from a drone.")
    ap.add_argument("photos", nargs="+", help="photo files")
    ap.add_argument("--model", required=True, help="the exported student, an .onnx file")
    ap.add_argument("--threshold", type=float, default=None,
                    help="answer 'not sure' when the largest probability is below this (default: the value in the .json file beside the model, else 0)")
    ap.add_argument("--json", action="store_true", help="one line of JSON per photo, with the probabilities")
    args = ap.parse_args(argv)
    from .onnx_model import Router
    try:
        router = Router(args.model, args.threshold)
    except Exception as e:  # a missing or broken model file
        print(f"cannot load the model: {e}", file=sys.stderr)
        return 1
    bad = 0
    for name in args.photos:
        img = cv2.imread(name, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{name}: cannot read this photo", file=sys.stderr)
            bad += 1
            continue
        r = router.read(img[:, :, ::-1].copy())
        if args.json:
            print(json.dumps({"photo": Path(name).name, "answer": r.label, "most_likely": r.best, "confidence": round(r.confidence, 4),
                              "probabilities": {k: round(v, 4) for k, v in r.probabilities.items()}}))
        else:
            tail = f" (most likely {r.best}, {r.confidence:.2f})" if r.declined else f" ({r.confidence:.2f})"
            print(f"{name}: {r.label}{tail}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

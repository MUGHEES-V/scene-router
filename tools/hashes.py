"""Write the SHA-256 of the frozen files (the exported networks and the teacher head), so that a result can be tied to them.

    python tools/hashes.py --models MODELS --run RUN --out results/frozen.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="results/frozen.json")
    args = ap.parse_args()
    files = {f"models/{k}.onnx": Path(args.models) / f"{k}.onnx" for k in ("teacher", "s0", "s1")}
    files["teacher_head.pt"] = Path(args.run) / "teacher_head.pt"
    out = {name: {"bytes": p.stat().st_size, "sha256": sha256_of(p)} for name, p in files.items()}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

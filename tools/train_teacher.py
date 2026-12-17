"""Fit the linear head of the teacher on frozen DINOv2 ViT-L/14 features.

    python D:/.../gpu_run.py --name scene-router-teacher -- python tools/train_teacher.py --cache CACHE --out RUN

Features of the training photos and their mirror images are taken once. The head is fitted three times (weight decay 0,
1e-4, 1e-2), and the one with the best accuracy on the tuning photos is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _data  # noqa: E402
from scene_router.nets import Teacher  # noqa: E402

WEIGHT_DECAYS = (0.0, 1e-4, 1e-2)


@torch.no_grad()
def extract(teacher: Teacher, data: _data.Set, flip: bool, dev: str, batch: int = 128) -> torch.Tensor:
    out = []
    for k in range(0, len(data), batch):
        x = torch.from_numpy(data.inputs(np.arange(k, min(len(data), k + batch)))).to(dev)
        if flip:
            x = x.flip(3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(teacher.features(x).float().cpu())
    return torch.cat(out)


def fit(x: torch.Tensor, y: torch.Tensor, wd: float, epochs: int = 300, seed: int = 0) -> torch.nn.Linear:
    g = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], 3).to(x.device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for k in range(0, len(x), 4096):
            i = perm[k:k + 4096]
            loss = torch.nn.functional.cross_entropy(head(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results/teacher.json")
    args = ap.parse_args()
    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    teacher = Teacher(Teacher.load_backbone()).to(dev).eval()
    train, tune = _data.Set(args.cache, "train"), _data.Set(args.cache, "tune")
    ftr = torch.cat([extract(teacher, train, False, dev), extract(teacher, train, True, dev)])
    ytr = torch.from_numpy(np.concatenate([train.labels, train.labels]))
    fte = extract(teacher, tune, False, dev)
    yte = torch.from_numpy(tune.labels)
    print("features", ftr.shape, fte.shape, round(time.time() - t0), "s", flush=True)
    mean, scale = ftr.mean(0), ftr.std(0) + 1e-6
    ztr, zte = ((ftr - mean) / scale).to(dev), ((fte - mean) / scale).to(dev)
    ytr, yte = ytr.to(dev), yte.to(dev)
    tried = {}
    for wd in WEIGHT_DECAYS:
        head = fit(ztr, ytr, wd)
        with torch.no_grad():
            acc = (head(zte).argmax(1) == yte).float().mean().item()
            tr = (head(ztr).argmax(1) == ytr).float().mean().item()
        tried[wd] = {"tune_accuracy": acc, "train_accuracy": tr, "state": {k: v.cpu() for k, v in head.state_dict().items()}}
        print("weight decay", wd, "tune accuracy", round(acc, 4), "train", round(tr, 4), flush=True)
    best = max(tried, key=lambda w: (tried[w]["tune_accuracy"], -w))
    teacher.mean.copy_(mean.to(dev))
    teacher.scale.copy_(scale.to(dev))
    teacher.head.load_state_dict({k: v.to(dev) for k, v in tried[best]["state"].items()})
    torch.save({"mean": teacher.mean.cpu(), "scale": teacher.scale.cpu(), "head": teacher.head.state_dict()}, out / "teacher_head.pt")
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps({
        "backbone": "facebook/dinov2-large", "train_photos": len(train), "tune_photos": len(tune), "chosen_weight_decay": best,
        "tried": {str(w): {k: v for k, v in r.items() if k != "state"} for w, r in tried.items()}, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

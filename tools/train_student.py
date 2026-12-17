"""Train the student, with or without the teacher.

    python D:/.../gpu_run.py --name scene-router-s1 -- python tools/train_student.py --kind s1 --cache CACHE --teacher RUN/teacher_head.pt --out RUN/s1
    python D:/.../gpu_run.py --name scene-router-s0 -- python tools/train_student.py --kind s0 --cache CACHE --out RUN/s0

`s0` learns from the hard labels only. `s1` adds the teacher: the loss is half cross-entropy and half KL divergence to the
teacher's answer on the same augmented crop (temperature 2). Same photos, steps, seed and settings otherwise. Saves a
checkpoint every 1,000 steps and resumes from it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _data  # noqa: E402
from scene_router.nets import Student, Teacher, distillation_loss  # noqa: E402

STEPS, BATCH, LR, WEIGHT_DECAY, WARMUP = 4000, 128, 1e-3, 0.01, 200


def lr_at(step: int, steps: int = STEPS) -> float:
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    return 0.5 * LR * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP)))


@torch.no_grad()
def accuracy(model: torch.nn.Module, data: _data.Set, dev: str) -> float:
    model.eval()
    right = 0
    for k in range(0, len(data), 200):
        idx = np.arange(k, min(len(data), k + 200))
        x = torch.from_numpy(data.inputs(idx)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            right += (model(x).argmax(1).cpu().numpy() == data.labels[idx]).sum()
    model.train()
    return float(right) / len(data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=["s0", "s1"], required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--teacher", help="teacher_head.pt, needed for s1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train, tune = _data.Set(args.cache, "train"), _data.Set(args.cache, "tune")
    student = Student(pretrained=True).to(dev).train()
    teacher = None
    if args.kind == "s1":
        teacher = Teacher(Teacher.load_backbone()).to(dev).eval().requires_grad_(False)
        saved = torch.load(args.teacher, map_location=dev)
        teacher.mean.copy_(saved["mean"])
        teacher.scale.copy_(saved["scale"])
        teacher.head.load_state_dict(saved["head"])
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    step, log, spent = 0, [], 0.0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        c = torch.load(ckpt, map_location=dev)
        student.load_state_dict(c["student"])
        opt.load_state_dict(c["opt"])
        step, log, spent = c["step"], c["log"], c["seconds"]
        print("resumed at step", step, flush=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed + step)
    feed = _data.batches(train.images, train.labels, BATCH, args.seed, start=step)
    t0 = time.time()
    run = 0.0
    while step < args.steps:
        xb, yb = next(feed)
        x = _data.gpu_augment(xb.to(dev, non_blocking=True), gen)
        y = yb.to(dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student(x)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(x)
                loss = distillation_loss(logits, t_logits, y, weight=0.5, temperature=2.0)
            else:
                loss = distillation_loss(logits, logits, y, weight=0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        run += loss.item()
        if step % 100 == 0:
            print(f"step {step} loss {run / 100:.4f} lr {lr_at(step, args.steps):.2e} {time.time() - t0:.0f}s", flush=True)
            log.append({"step": step, "loss": run / 100})
            run = 0.0
        if step % 1000 == 0 or step == args.steps:
            acc = accuracy(student, tune, dev)
            log.append({"step": step, "tune_accuracy": acc})
            print(f"step {step} tune accuracy {acc:.4f}", flush=True)
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "step": step, "log": log, "seconds": spent + time.time() - t0}, ckpt)
    torch.save(student.state_dict(), out / "student.pt")
    res = Path(args.results or f"results/training/{args.kind}.json")
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps({"kind": args.kind, "steps": args.steps, "batch": BATCH, "seed": args.seed, "lr": LR, "weight_decay": WEIGHT_DECAY,
                               "train_photos": len(train), "tune_photos": len(tune), "seconds": round(spent + time.time() - t0),
                               "final_tune_accuracy": log[-1].get("tune_accuracy"), "log": log}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Make the demonstration pictures from the credited photos of tools/photos.json.

    python tools/demo.py --photos PHOTOS --models MODELS --run RUN

Runs S1 (ONNX Runtime) with the not-sure threshold from its .json file, and S0 and the teacher for comparison, on each
photo. Writes media/works.jpg (photos S1 got right), media/misses.jpg (photos S1 got wrong or declined) and
results/demo.json. Which photo goes in which picture is decided by the result, never by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scene_router import CLASSES  # noqa: E402
from scene_router.onnx_model import Router  # noqa: E402

HERE = Path(__file__).resolve().parent
TILE_W, TILE_H, BAR, COLUMNS = 400, 300, 62, 3
GREEN, AMBER, RED = (40, 140, 60), (30, 130, 220), (40, 40, 200)       # BGR


def letterbox(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    k = min(TILE_W / w, TILE_H / h)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE_H, TILE_W, 3), 24, np.uint8)
    y, x = (TILE_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def tile(bgr: np.ndarray, lines: list[str], colour: tuple) -> np.ndarray:
    bar = np.full((BAR, TILE_W, 3), 24, np.uint8)
    cv2.rectangle(bar, (0, 0), (TILE_W, 5), colour, -1)
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (8, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([letterbox(bgr), bar])


def sheet(tiles: list[np.ndarray]) -> np.ndarray:
    blank = np.full_like(tiles[0], 24)
    rows = [np.hstack(tiles[k:k + COLUMNS] + [blank] * (COLUMNS - len(tiles[k:k + COLUMNS]))) for k in range(0, len(tiles), COLUMNS)]
    return np.vstack(rows)


def save(path: Path, tiles: list[np.ndarray], quality: int = 85) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sheet(tiles)
    while True:
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if path.stat().st_size < 480_000 or quality <= 50:
            return
        quality -= 5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--media", default="media")
    args = ap.parse_args()
    s1 = Router(Path(args.models) / "s1.onnx")
    s0 = Router(Path(args.models) / "s0.onnx", threshold=0.0)
    import torch
    from scene_router import prep
    from scene_router.nets import Teacher
    teacher = Teacher(Teacher.load_backbone()).eval()
    saved = torch.load(Path(args.run) / "teacher_head.pt", map_location="cpu")
    teacher.mean.copy_(saved["mean"])
    teacher.scale.copy_(saved["scale"])
    teacher.head.load_state_dict(saved["head"])
    photos = json.loads((HERE / "photos.json").read_text(encoding="utf-8"))
    rows, good, bad, shown = [], [], [], {}
    for p in photos:
        bgr = cv2.imread(str(Path(args.photos) / p["file"]), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"{p['file']}: missing, run tools/fetch_photos.py", file=sys.stderr)
            return 1
        rgb = bgr[:, :, ::-1].copy()
        r1, r0 = s1.read(rgb), s0.read(rgb)
        with torch.no_grad():
            tp = torch.softmax(teacher(torch.from_numpy(prep.to_input(prep.prepare(rgb)))), 1)[0].numpy()
        truth = p["truth"]
        outcome = "declined" if r1.declined else "right" if r1.best == truth else "wrong"
        rows.append({"photo": p["file"], "truth": truth, "s1_answer": r1.label, "s1_most_likely": r1.best, "s1_probabilities": {k: round(v, 4) for k, v in r1.probabilities.items()},
                     "s0_most_likely": r0.best, "s0_confidence": round(r0.confidence, 4), "teacher_most_likely": CLASSES[int(tp.argmax())], "teacher_confidence": round(float(tp.max()), 4),
                     "outcome": outcome, "camera_pitch": p.get("camera_pitch"), "height_above_takeoff_m": p.get("height_above_takeoff_m")})
        extra = f" pitch {p['camera_pitch']:.0f}, {p['height_above_takeoff_m']:.1f} m" if p.get("camera_pitch") is not None else ""
        lines = [f"{p['file'][:-4]}: truth {truth}{extra}", f"S1: {r1.label} ({r1.confidence:.2f})" + (f", likely {r1.best}" if r1.declined else "")]
        if outcome == "right":
            shown[truth] = shown.get(truth, 0) + 1
            if shown[truth] <= 2:                      # two right answers of each class in the first picture
                good.append(tile(bgr, lines, GREEN))
        else:
            bad.append(tile(bgr, lines, AMBER if outcome == "declined" else RED))
        print(rows[-1]["photo"], truth, "->", r1.label, round(r1.confidence, 3), "| S0", r0.best, "| teacher", CLASSES[int(tp.argmax())], flush=True)
    media = Path(args.media)
    if good:
        save(media / "works.jpg", sorted(good, key=lambda g: 0)[:6])
    if bad:
        save(media / "misses.jpg", bad[:6])
    Path("results").mkdir(exist_ok=True)
    Path("results/demo.json").write_text(json.dumps({"threshold": s1.threshold, "photos": rows}, indent=1) + "\n")
    print(f"{sum(shown.values())} right, {len(bad)} wrong or declined")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

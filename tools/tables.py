"""Print every table and every pass mark of the README from the result files. No figure is typed by hand.

    python tools/tables.py                # reads results/heldout.json, tuning.json, export/*.json
    python tools/tables.py --rehearsal    # the same tables from results/rehearsal.json (tuning photos)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scene_router import CLASSES, threshold  # noqa: E402

MODELS = [("b0_majority", "B0 always the most common class"), ("b1_clip", "B1 CLIP ViT-B/32, zero-shot"), ("b2_statistics", "B2 four picture statistics"),
          ("teacher", "Teacher: DINOv2 ViT-L/14 frozen, linear head"), ("s0", "S0 EfficientNet-B0 alone"), ("s1", "S1 EfficientNet-B0 taught by the teacher")]
RESAMPLES = 1000
PITCH_BINS = (("steeper than -60", -1e9, -60), ("-60 to -20", -60, -20), ("shallower than -20", -20, 1e9))
HEIGHT_BINS = (("up to 4 m", -1e9, 4), ("4 to 10 m", 4, 10), ("above 10 m", 10, 1e9))


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def parts(result: dict) -> dict:
    """The named test sets of the README, each as (labels, {model: probabilities}, extra), from the sets of the result file."""
    s = result["sets"]
    out = {}
    if "same" in s:
        out["same"] = s["same"]
    for name, label, key in (("sun_inside", 0, "sun"), ("sun_outside", 1, "sun"), ("mit_inside", 0, "mit"), ("scan_drone", 2, "scan")):
        if key in s:
            sel = [i for i, y in enumerate(s[key]["labels"]) if y == label]
            out[name] = {"labels": [s[key]["labels"][i] for i in sel], "source": [s[key]["source"][i] for i in sel],
                         "probabilities": {m: [p[i] for i in sel] for m, p in s[key]["probabilities"].items()},
                         "extra": {k: [v[i] for i in sel] for k, v in s[key].get("extra", {}).items()}}
    if "tune" in s:
        out["tune"] = s["tune"]
    return out


def arrays(part: dict, model: str) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(part["labels"]), np.asarray(part["probabilities"][model], dtype=float)


def accuracy(part: dict, model: str) -> float:
    y, p = arrays(part, model)
    return float((p.argmax(1) == y).mean())


def recall(part: dict, model: str, cls: int) -> tuple[float, int]:
    y, p = arrays(part, model)
    sel = y == cls
    return float((p.argmax(1)[sel] == cls).mean()), int(sel.sum())


def interval(correct: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95 per cent interval of a mean over photos from 1,000 resamples of the photos."""
    rng = np.random.default_rng(seed)
    means = np.array([correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(RESAMPLES)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def different_source(parts_: dict, model: str) -> float:
    """Mean of the recall of inside on SUN397, outside on SUN397 and drone on the drone scans."""
    return float(np.mean([recall(parts_[n], model, c)[0] for n, c in (("sun_inside", 0), ("sun_outside", 1), ("scan_drone", 2))]))


def paired_difference(parts_: dict, a: str, b: str, seed: int = 0) -> dict:
    """Model a minus model b on the mean of the three different-source recalls, with the same resampled photos for both."""
    rng = np.random.default_rng(seed)
    names = (("sun_inside", 0), ("sun_outside", 1), ("scan_drone", 2))
    right = {n: (arrays(parts_[n], a)[1].argmax(1) == c, arrays(parts_[n], b)[1].argmax(1) == c) for n, c in names}
    point = float(np.mean([r[0].mean() - r[1].mean() for r in right.values()]))
    draws = []
    for _ in range(RESAMPLES):
        d = []
        for ra, rb in right.values():
            i = rng.integers(0, len(ra), len(ra))
            d.append(ra[i].mean() - rb[i].mean())
        draws.append(np.mean(d))
    return {"difference": point, "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5))}


def paired_same(part: dict, a: str, b: str, seed: int = 0) -> dict:
    y, pa = arrays(part, a)
    _, pb = arrays(part, b)
    ra, rb = pa.argmax(1) == y, pb.argmax(1) == y
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(y), len(y))
        draws.append(ra[i].mean() - rb[i].mean())
    return {"difference": float(ra.mean() - rb.mean()), "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5))}


def confusion(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    m = np.zeros((3, 3), dtype=int)
    for y, g in zip(labels, probabilities.argmax(1)):
        m[y, g] += 1
    return m


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def same_source_table(P: dict) -> str:
    part = P["same"]
    y = np.asarray(part["labels"])
    rows = []
    for key, name in MODELS:
        correct = arrays(part, key)[1].argmax(1) == y
        lo, hi = interval(correct)
        rec = [pct(recall(part, key, c)[0]) for c in range(3)]
        rows.append([name, pct(correct.mean()), f"{pct(lo)} to {pct(hi)}", *rec])
    n = [int((y == c).sum()) for c in range(3)]
    return table(["Model", f"Accuracy (n = {len(y)})", "95% interval", f"Inside recall (n = {n[0]})", f"Outside recall (n = {n[1]})", f"Drone recall (n = {n[2]})"], rows)


def different_source_table(P: dict) -> str:
    cols = (("sun_inside", 0, "SUN397 inside"), ("sun_outside", 1, "SUN397 outside"), ("mit_inside", 0, "MIT Indoor 67 inside"), ("scan_drone", 2, "Drone scans"))
    rows = []
    for key, name in MODELS:
        cells = [pct(recall(P[n], key, c)[0]) for n, c, _ in cols]
        rows.append([name, *cells, pct(different_source(P, key))])
    header = ["Model (recall of the one class of each set)"] + [f"{t} (n = {recall(P[n], 's1', c)[1]})" for n, c, t in cols] + ["Mean of SUN397 inside, SUN397 outside, drone scans"]
    return table(header, rows)


def confusion_tables(P: dict) -> str:
    out = []
    same = P["same"]
    pooled_y = np.concatenate([np.asarray(P[n]["labels"]) for n in ("sun_inside", "sun_outside", "scan_drone")])
    pooled_p = np.concatenate([arrays(P[n], "s1")[1] for n in ("sun_inside", "sun_outside", "scan_drone")])
    for title, y, p in (("S1 on the same-source test", *arrays(same, "s1")), ("S1 on SUN397 and the drone scans together", pooled_y, pooled_p)):
        m = confusion(y, p)
        out.append(f"{title} (rows: true class, columns: answer)\n\n" + table([""] + list(CLASSES), [[f"true {c}"] + [str(v) for v in m[i]] for i, c in enumerate(CLASSES)]))
    return "\n\n".join(out)


def distillation_table(P: dict) -> str:
    d = paired_difference(P, "s1", "s0")
    s = paired_same(P["same"], "s1", "s0")
    rows = [["Same-source test (3 classes, accuracy)", pct(accuracy(P["same"], "s0")), pct(accuracy(P["same"], "s1")), f"{100 * s['difference']:+.1f} points ({100 * s['low']:+.1f} to {100 * s['high']:+.1f})"],
            ["Different source (mean of the three recalls)", pct(different_source(P, "s0")), pct(different_source(P, "s1")), f"{100 * d['difference']:+.1f} points ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})"]]
    for n, c, t in (("sun_inside", 0, "SUN397 inside"), ("sun_outside", 1, "SUN397 outside"), ("mit_inside", 0, "MIT Indoor 67 inside"), ("scan_drone", 2, "Drone scans")):
        a, b = recall(P[n], "s0", c)[0], recall(P[n], "s1", c)[0]
        rows.append([f"{t} (n = {recall(P[n], 's1', c)[1]})", pct(a), pct(b), f"{100 * (b - a):+.1f} points"])
    return table(["Test", "S0 (no teacher)", "S1 (teacher)", "S1 minus S0 (95% interval of the paired difference)"], rows)


def size_table(export: dict) -> str:
    names = (("teacher", "Teacher"), ("s0", "S0"), ("s1", "S1"))
    rows = [[n, f"{export[k]['megabytes']} MB", f"{1000 * export[k]['seconds_median']:.0f} ms", f"{export[k]['largest_softmax_difference_from_pytorch']:.1e}"] for k, n in names if k in export]
    return table(["Model (ONNX, float32)", "File size", "Median time of the network for one input on the processor (30 runs)", "Largest difference of the softmax from PyTorch"], rows)


def decline_table(P: dict, t: float) -> str:
    rows = []
    for n, c, title in (("same", None, "Same-source test"), ("sun_inside", 0, "SUN397 inside"), ("sun_outside", 1, "SUN397 outside"), ("mit_inside", 0, "MIT Indoor 67 inside"), ("scan_drone", 2, "Drone scans")):
        y, p = arrays(P[n], "s1")
        guess, declined = threshold.apply(p, t)
        kept = ~declined
        acc = float((guess[kept] == y[kept]).mean()) if kept.any() else float("nan")
        rows.append([f"{title} (n = {len(y)})", pct((guess == y).mean()), pct(declined.mean()), pct(acc), str(int(kept.sum()))])
    return table([f"Test (threshold {t:.2f})", "Accuracy with no declining", "Declined", "Accuracy on the photos kept", "Photos kept"], rows)


def pitch_table(P: dict) -> str:
    part = P["scan_drone"]
    extra = part["extra"]
    rows = []
    for label, key, bins in (("Camera pitch", "pitch", PITCH_BINS), ("Height above take-off", "altitude", HEIGHT_BINS)):
        vals = np.asarray([np.nan if v is None else v for v in extra[key]], dtype=float)
        for name, lo, hi in bins:
            sel = (vals >= lo) & (vals < hi)
            if not sel.any():
                rows.append([label, name, "0", "-", "-", "-"])
                continue
            cells = []
            for m in ("teacher", "s0", "s1"):
                y, p = arrays(part, m)
                cells.append(pct((p.argmax(1)[sel] == y[sel]).mean()))
            rows.append([label, name, str(int(sel.sum())), *cells])
    return table(["Scan frames by", "Bin", "Frames", "Teacher recall", "S0 recall", "S1 recall"], rows)


def drone_outside_table(P: dict) -> str:
    """Where the errors between drone and outside are, for S1."""
    rows = []
    for n, title in (("same", "Same-source test"), ("sun_outside", "SUN397 outside"), ("scan_drone", "Drone scans")):
        y, p = arrays(P[n], "s1")
        g = p.argmax(1)
        rows.append([f"{title} (n = {len(y)})", str(int(((y == 1) & (g == 2)).sum())), str(int(((y == 2) & (g == 1)).sum())), str(int(((y == 0) & (g == 2)).sum())), str(int(((y == 2) & (g == 0)).sum()))])
    return table(["Set", "Outside called drone", "Drone called outside", "Inside called drone", "Drone called inside"], rows)


def statistics_check(P: dict) -> tuple[str, float]:
    """B2 on drone against outside only (the class with the smaller probability of the two is dropped), same-source test."""
    y, p = arrays(P["same"], "b2_statistics")
    sel = y != 0
    guess = np.where(p[sel][:, 1] >= p[sel][:, 2], 1, 2)
    acc = float((guess == y[sel]).mean())
    return table(["Check", "Result"], [[f"B2, drone against outside only, same-source test (n = {int(sel.sum())})", pct(acc)]]), acc


def marks(P: dict, export: dict, tuning: dict) -> str:
    m, out = {}, []
    acc = {k: accuracy(P["same"], k) for k, _ in MODELS}
    diff = {k: different_source(P, k) for k, _ in MODELS}
    each = {n: recall(P[n], "s1", c)[0] for n, c in (("sun_inside", 0), ("sun_outside", 1), ("scan_drone", 2))}
    m[1] = (acc["teacher"] >= 0.95 and acc["s1"] >= 0.95, f"teacher {pct(acc['teacher'])}, S1 {pct(acc['s1'])}, n = {len(P['same']['labels'])}")
    m[2] = (diff["s1"] >= 0.90 and min(each.values()) >= 0.85, f"mean {pct(diff['s1'])}; SUN397 inside {pct(each['sun_inside'])}, SUN397 outside {pct(each['sun_outside'])}, drone scans {pct(each['scan_drone'])}")
    m[3] = (acc["teacher"] - acc["s1"] <= 0.02 and diff["teacher"] - diff["s1"] <= 0.02,
            f"same source: teacher minus S1 {100 * (acc['teacher'] - acc['s1']):+.1f} points; different source {100 * (diff['teacher'] - diff['s1']):+.1f} points")
    d, s = paired_difference(P, "s1", "s0"), paired_same(P["same"], "s1", "s0")
    m[4] = (d["difference"] >= 0.01 and d["low"] > 0 and s["difference"] >= 0, f"different source S1 minus S0 {100 * d['difference']:+.1f} points (interval {100 * d['low']:+.1f} to {100 * d['high']:+.1f}); same source {100 * s['difference']:+.1f} points")
    if export:
        ok = (export["s1"]["megabytes"] <= 25 and export["s1"]["seconds_median"] <= 0.05 and export["teacher"]["megabytes"] >= 10 * export["s1"]["megabytes"]
              and export["teacher"]["seconds_median"] >= 10 * export["s1"]["seconds_median"] and export["s1"]["largest_softmax_difference_from_pytorch"] <= 1e-3)
        m[5] = (ok, f"S1 {export['s1']['megabytes']} MB, {1000 * export['s1']['seconds_median']:.0f} ms; teacher {export['teacher']['megabytes']} MB, {1000 * export['teacher']['seconds_median']:.0f} ms; difference {export['s1']['largest_softmax_difference_from_pytorch']:.1e}")
    beats = all(acc["s1"] > acc[b] and diff["s1"] > diff[b] for b in ("b0_majority", "b1_clip", "b2_statistics"))
    m[6] = (beats, "same source / different source: " + "; ".join(f"{n} {pct(acc[k])} / {pct(diff[k])}" for k, n in (("b0_majority", "B0"), ("b1_clip", "B1"), ("b2_statistics", "B2"), ("s1", "S1"))))
    t = tuning["threshold"]["s1"]["threshold"]
    ok7, bits = True, []
    for n, c in (("sun_inside", 0), ("sun_outside", 1), ("scan_drone", 2)):
        y, p = arrays(P[n], "s1")
        guess, declined = threshold.apply(p, t)
        kept = ~declined
        a = float((guess[kept] == y[kept]).mean()) if kept.any() else 0.0
        ok7 &= a >= 0.95 and declined.mean() <= 0.25
        bits.append(f"{n} kept accuracy {pct(a)}, declined {pct(declined.mean())}")
    m[7] = (ok7, f"threshold {t:.2f}; " + "; ".join(bits))
    _, b2 = statistics_check(P)
    m[8] = (b2 <= 0.70, f"B2 drone against outside {pct(b2)}")
    part = P["scan_drone"]
    pitch = np.asarray([np.nan if v is None else v for v in part["extra"]["pitch"]], dtype=float)
    sel = pitch >= -20
    y, p = arrays(part, "s1")
    r = float((p.argmax(1)[sel] == y[sel]).mean()) if sel.any() else float("nan")
    m[9] = (bool(sel.any()) and r >= 0.70, f"S1 recall on scan frames shallower than -20 degrees {pct(r)} (n = {int(sel.sum())})")
    names = {1: "Same-source accuracy at least 95% (teacher and S1)", 2: "Different source: mean at least 90%, each at least 85%", 3: "S1 within 2 points of the teacher",
             4: "Distillation helps (at least 1 point, interval above zero, same source not worse)", 5: "Size and speed (S1 at most 25 MB and 50 ms, 10 times below the teacher)",
             6: "S1 beats B0, B1 and B2", 7: "Not sure: at least 95% right on the rest and at most 25% declined", 8: "B2 at most 70% on drone against outside",
             9: "Drone recall at least 70% on low camera pitch"}
    for k in sorted(m):
        out.append([f"{k}. {names[k]}", "met" if m[k][0] else "**missed**", m[k][1]])
    return table(["Mark, set before the run", "Result", "Figures"], out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)
    result = json.loads((res / ("rehearsal.json" if args.rehearsal else "heldout.json")).read_text())
    P = parts(result)
    tuning = json.loads((res / "tuning.json").read_text())
    export = {k: json.loads(f.read_text()) for k in ("teacher", "s0", "s1") if (f := res / "export" / f"{k}.json").exists()}
    if args.rehearsal:
        print(same_source_table({"same": P["tune"]}))
        return 0
    print("SAME SOURCE\n\n" + same_source_table(P) + "\n")
    print("DIFFERENT SOURCE\n\n" + different_source_table(P) + "\n")
    print("CONFUSION\n\n" + confusion_tables(P) + "\n")
    print("DISTILLATION\n\n" + distillation_table(P) + "\n")
    print("SIZE\n\n" + size_table(export) + "\n")
    print("DECLINE\n\n" + decline_table(P, tuning["threshold"]["s1"]["threshold"]) + "\n")
    print("PITCH\n\n" + pitch_table(P) + "\n")
    print("DRONE AND OUTSIDE\n\n" + drone_outside_table(P) + "\n")
    print("STATISTICS CHECK\n\n" + statistics_check(P)[0] + "\n")
    print("MARKS\n\n" + marks(P, export, tuning))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

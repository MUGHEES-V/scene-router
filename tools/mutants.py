"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package and tools. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('scene_router/prep.py', 'k = size / min(h, w)', 'k = size / max(h, w)', 'the photo is scaled by its long side'),
    ('scene_router/prep.py', 'y, x = (nh - size) // 2, (nw - size) // 2', 'y, x = 0, 0', 'the square is cut from the corner'),
    ('scene_router/prep.py', 'return square if already_small_jpeg else jpeg_round_trip(square)', 'return square', 'no photo goes through JPEG'),
    ('scene_router/prep.py', 'return square if already_small_jpeg else jpeg_round_trip(square)', 'return jpeg_round_trip(square)', 'small JPEG photos are compressed again'),
    ('scene_router/prep.py', 'x = (small.astype(np.float32) / 255.0 - MEAN) / STD', 'x = (small.astype(np.float32) / 255.0 - MEAN)', 'the input is not divided by the spread'),
    ('scene_router/prep.py', 'if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:', 'if rgb.ndim != 3:', 'a wrong kind of photo is let through'),
    ('scene_router/labels.py', 'out[name] = INSIDE if io == "1" else OUTSIDE', 'out[name] = OUTSIDE if io == "1" else INSIDE', 'inside and outside are swapped'),
    ('scene_router/labels.py', 'ids.append(INSIDE if line.split()[1] == "1" else OUTSIDE)', 'ids.append(OUTSIDE if line.split()[1] == "1" else INSIDE)', 'inside and outside are swapped in the category numbers'),
    ('scene_router/labels.py', 'if name in places:\n        return places[name]', 'if False:\n        return places[name]', 'the exact name of a Places365 category is ignored'),
    ('scene_router/labels.py', 'if last in INSIDE_ENDINGS:', 'if last in OUTSIDE_ENDINGS:', 'indoor names are called outside'),
    ('scene_router/labels.py', '.replace("_", " ")', '', 'underscores stay in the category names'),
    ('scene_router/labels.py', 'if io not in ("1", "2"):', 'if False:', 'an unknown value is let through'),
    ('tools/_split.py', 'return "tune" if b < 10 else "test" if b < 30 else "train"', 'return "tune" if b < 20 else "test" if b < 30 else "train"', 'twice as many drone groups go to tuning'),
    ('tools/_split.py', 'return "tune" if b < 10 else "test" if b < 30 else "train"', 'return "tune" if b < 10 else "test" if b < 50 else "train"', 'too many drone groups go to the test'),
    ('tools/_split.py', 'return sorted(items, key=lambda it: order_key(it["id"]))[:cap]', 'return sorted(items, key=lambda it: order_key(it["id"]))[:cap + 1]', 'one photo too many is taken'),
    ('tools/_split.py', 'return sorted(items, key=lambda it: order_key(it["id"]))[:cap]', 'return items[:cap]', 'the photos are taken in file order, not hash order'),
    ('tools/_split.py', 'return "visdrone-" + stem, "visdrone-" + stem.split("_")[0]', 'return "visdrone-" + stem, "visdrone-" + stem', 'every VisDrone photo is its own group'),
    ('scene_router/nets.py', 'return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)', 'return torch.cat([h[:, 1:].mean(1), h[:, 0]], dim=1)', 'the class token and the mean patch token are swapped'),
    ('scene_router/nets.py', 'return self.head((feats.float() - self.mean) / self.scale)', 'return self.head(feats.float() / self.scale)', 'the mean of the features is not taken off'),
    ('scene_router/nets.py', 'return (1 - weight) * ce + weight * t * t * kl', 'return (1 - weight) * ce + weight * kl', 'the temperature factor is missing'),
    ('scene_router/nets.py', 'return (1 - weight) * ce + weight * t * t * kl', 'return ce + weight * t * t * kl', 'the hard-label part keeps its full weight'),
    ('scene_router/nets.py', 'nn.functional.softmax(teacher_logits.float() / t, dim=1)', 'nn.functional.softmax(teacher_logits.float(), dim=1)', 'the teacher is not softened'),
    ('scene_router/nets.py', 'nn.functional.log_softmax(student_logits.float() / t, dim=1)', 'nn.functional.log_softmax(student_logits.float(), dim=1)', 'the student is not softened'),
    ('scene_router/threshold.py', 'return p.argmax(1), p.max(1) < threshold', 'return p.argmax(1), p.max(1) <= threshold', 'a probability equal to the threshold is declined'),
    ('scene_router/threshold.py', 'if keep.sum() and right[keep].mean() >= target:', 'if keep.sum() and right.mean() >= target:', 'the accuracy is measured on all photos, not the kept ones'),
    ('scene_router/threshold.py', 'for t in np.arange(0.0, FALLBACK + 1e-9, STEP):', 'for t in np.arange(0.0, 1.0 + 1e-9, STEP):', 'a threshold of 1.00 can be chosen'),
    ('scene_router/threshold.py', 'FALLBACK = 0.99', 'FALLBACK = 0.5', 'the fallback threshold is too low'),
    ('scene_router/threshold.py', 'best, reached = FALLBACK, False', 'best, reached = FALLBACK, True', 'a missed target is reported as reached'),
    ('scene_router/stats.py', 'return np.array([np.log(len(buf)),', 'return np.array([len(buf),', 'the file size is not on a log scale'),
    ('scene_router/stats.py', 'grad[:-1] += 2 * self.ridge * w[:-1]', 'pass', 'the gradient leaves out the ridge'),
    ('scene_router/onnx_model.py', 'declined = bool(p[k] < self.threshold)', 'declined = bool(p[k] > self.threshold)', 'sure answers are declined'),
    ('scene_router/onnx_model.py', 'NOT_SURE if declined else CLASSES[k]', 'CLASSES[k]', 'a declined photo still gets its class as the answer'),
    ('scene_router/onnx_model.py', 'if threshold is None and info.exists():', 'if False:', 'the threshold beside the model is not read'),
    ('scene_router/onnx_model.py', 'z = z - z.max(axis=-1, keepdims=True)', 'pass', 'the softmax can overflow'),
    ('scene_router/cli.py', 'return 1 if bad else 0', 'return 0', 'a photo that cannot be read gives exit code 0'),
    ('scene_router/cli.py', 'r = router.read(img[:, :, ::-1].copy())', 'r = router.read(img)', 'blue and red are swapped'),
    ('scene_router/cli.py', 'print(f"cannot load the model: {e}", file=sys.stderr)\n        return 1', 'raise', 'a broken model file gives a traceback'),
    ('tools/train_student.py', 'return LR * (step + 1) / WARMUP', 'return LR', 'no warm-up'),
    ('tools/train_student.py', 'return 0.5 * LR * (1 + math.cos(', 'return LR * (1 + math.cos(', 'the schedule starts at twice the rate'),
    ('tools/_data.py', 'flip = (torch.rand(n, device=dev, generator=generator) < 0.5).float() * 2 - 1', 'flip = torch.ones(n, device=dev)', 'no photo is mirrored'),
    ('tools/_data.py', 'if step >= start:', 'if step > start:', 'a resumed run skips one batch too many'),
    ('tools/_data.py', 'idx = np.sort(order[k:k + size])', 'idx = np.sort(order[:size])', 'every batch shows the same photos'),
    ('tools/tables.py', 'return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))', 'return float(np.percentile(means, 5)), float(np.percentile(means, 95))', 'the interval is the 90 per cent interval'),
    ('tools/tables.py', 'return float(np.mean([recall(parts_[n], model, c)[0] for n, c in (("sun_inside", 0), ("sun_outside", 1), ("scan_drone", 2))]))', 'return float(np.mean([recall(parts_[n], model, c)[0] for n, c in (("sun_inside", 0), ("sun_outside", 1), ("mit_inside", 0))]))', 'the drone scans are left out of the different-source mean'),
    ('tools/tables.py', 'm[1] = (acc["teacher"] >= 0.95 and acc["s1"] >= 0.95,', 'm[1] = (acc["teacher"] >= 0.95 or acc["s1"] >= 0.95,', 'mark 1 needs only one of the two'),
    ('tools/tables.py', 'm[4] = (d["difference"] >= 0.01 and d["low"] > 0 and s["difference"] >= 0,', 'm[4] = (d["difference"] >= 0.01 and s["difference"] >= 0,', 'mark 4 ignores the interval'),
    ('tools/tables.py', 'sel = pitch >= -20', 'sel = pitch >= -60', 'mark 9 takes the wrong frames'),
    ('tools/tables.py', 'm[y, g] += 1', 'm[g, y] += 1', 'the confusion matrix is transposed'),
    ('tools/evaluate.py', 'if args.part == "test" and target.exists():', 'if False:', 'the held-out run can be made twice'),
    ('tools/build_cache.py', 'rf\'{key}="([-+0-9.]+)"\'', 'rf\'{key}="([0-9.]+)"\'', 'a negative camera pitch is not read'),
    ('tools/fetch.py', 'if entry.get("sha256") and sha256_of(dest) != entry["sha256"]:', 'if False:', 'a download with the wrong hash is kept'),
    ('tools/fetch.py', '(entry.get("sha256") is None or sha256_of(dest) == entry["sha256"])', '(True)', 'a damaged local file counts as present'),
    ('tools/export_onnx.py', 'got /= got.sum(1, keepdims=True)', 'pass', 'the ONNX softmax is not normalised'),
]


def run_tests(work: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(work), str(ROOT / "tests"), str(work / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"), "--rootdir", str(work), "-c", os.devnull],
                          cwd=work, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    ignore = shutil.ignore_patterns("__pycache__")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "scene_router", clean / "scene_router", ignore=ignore)
        shutil.copytree(ROOT / "tools", clean / "tools", ignore=ignore)
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean, work)
            path = work / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
            shutil.rmtree(work, ignore_errors=True)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())

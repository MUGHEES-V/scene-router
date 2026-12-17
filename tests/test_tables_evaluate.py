import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import evaluate
import tables

ROOT = Path(__file__).resolve().parent.parent


def onehot(guess, n_wrong=0):
    p = np.full((len(guess), 3), 0.05)
    p[np.arange(len(guess)), guess] = 0.9
    return p


def fake_result(s1_right=1.0, s0_right=1.0):
    """A result file with 100 photos per class on every set; S1 and S0 are right on the given share."""
    def probs(labels, right):
        labels = np.asarray(labels)
        guess = np.where(np.arange(len(labels)) % 100 < right * 100, labels, (labels + 1) % 3)
        return onehot(guess).round(5).tolist()

    def one(labels, source, extra=None):
        labels = list(labels)
        return {"labels": labels, "source": [source] * len(labels), "id": [f"{source}{i}" for i in range(len(labels))], "extra": extra or {},
                "probabilities": {m: probs(labels, r) for m, r in (("b0_majority", 0.34), ("b1_clip", 0.6), ("b2_statistics", 0.5), ("teacher", 1.0), ("s0", s0_right), ("s1", s1_right))}}
    same = one([0] * 100 + [1] * 100 + [2] * 100, "same")
    sun = one([0] * 100 + [1] * 100, "sun")
    mit = one([0] * 100, "mit")
    scan = one([2] * 100, "scan", {"pitch": [-80.0] * 50 + [-10.0] * 50, "altitude": [2.0] * 100})
    return {"sets": {"same": same, "sun": sun, "mit": mit, "scan": scan}}


def test_parts_split_the_sets_by_class():
    P = tables.parts(fake_result())
    assert set(P) == {"same", "sun_inside", "sun_outside", "mit_inside", "scan_drone"}
    assert set(P["sun_inside"]["labels"]) == {0} and set(P["sun_outside"]["labels"]) == {1} and set(P["scan_drone"]["labels"]) == {2}
    assert len(P["scan_drone"]["extra"]["pitch"]) == 100


def test_accuracy_recall_and_different_source_mean():
    P = tables.parts(fake_result(s1_right=0.9))
    assert abs(tables.accuracy(P["same"], "s1") - 0.9) < 1e-9
    assert tables.recall(P["same"], "s1", 2) == (0.9, 100)
    assert abs(tables.different_source(P, "s1") - 0.9) < 1e-9 and tables.different_source(P, "teacher") == 1.0


def test_interval_contains_the_estimate_and_narrows_with_more_photos():
    small, large = np.array([1, 0] * 20), np.array([1, 0] * 2000)
    for a in (small, large):
        lo, hi = tables.interval(a)
        assert lo <= a.mean() <= hi
    assert np.subtract(*tables.interval(small)[::-1]) > np.subtract(*tables.interval(large)[::-1])


def test_paired_difference_is_positive_when_s1_is_better():
    P = tables.parts(fake_result(s1_right=0.95, s0_right=0.8))
    d = tables.paired_difference(P, "s1", "s0")
    assert abs(d["difference"] - 0.15) < 1e-9 and d["low"] > 0
    same = tables.paired_same(P["same"], "s1", "s0")
    assert abs(same["difference"] - 0.15) < 1e-9
    assert tables.paired_difference(P, "s1", "s1")["difference"] == 0


def test_confusion_matrix_counts():
    m = tables.confusion(np.array([0, 0, 1, 2]), np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], float))
    assert m.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_pitch_table_uses_the_bins():
    P = tables.parts(fake_result())
    text = tables.pitch_table(P)
    assert "steeper than -60 | 50" in text and "shallower than -20 | 50" in text and "up to 4 m | 100" in text


def test_marks_all_met_for_a_perfect_fake_and_missed_when_degraded():
    tuning = {"threshold": {"s1": {"threshold": 0.5}}}
    export = {"teacher": {"megabytes": 1200.0, "seconds_median": 1.0, "largest_softmax_difference_from_pytorch": 1e-6},
              "s1": {"megabytes": 20.0, "seconds_median": 0.02, "largest_softmax_difference_from_pytorch": 1e-6}}
    good = tables.marks(tables.parts(fake_result()), export, tuning)
    assert good.count("| met |") == 8 and "**missed**" in good          # mark 4 needs a gain, mark 8 B2 is not above 70%?
    bad = tables.marks(tables.parts(fake_result(s1_right=0.6, s0_right=0.6)), export, tuning)
    assert "| 1. Same-source accuracy at least 95% (teacher and S1) | **missed**" in bad and "| 2. " in bad


def test_decline_table_counts_kept_photos():
    text = tables.decline_table(tables.parts(fake_result()), 0.5)
    assert "Declined" in text and "100.0%" in text


def test_evaluate_refuses_a_second_held_out_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "heldout.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--cache", "c", "--run", "r", "--models", "m"])
    assert evaluate.main() == 3
    assert (tmp_path / "results" / "heldout.json").read_text() == "{}"


def test_evaluate_script_refuses_when_started_as_a_program(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "heldout.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "evaluate.py"), "--cache", "c", "--run", "r", "--models", "m"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 3 and "made once" in r.stderr


def test_interval_is_the_95_per_cent_interval():
    correct = np.array([1, 0] * 500)                    # 1,000 photos, half right: the normal width is about 0.062
    lo, hi = tables.interval(correct)
    assert 0.058 < hi - lo < 0.067


def test_different_source_mean_uses_the_drone_scans_not_mit():
    r = fake_result()
    wrong = onehot(np.zeros(100, dtype=int)).round(5).tolist()      # S1 calls every scan frame inside
    r["sets"]["scan"]["probabilities"]["s1"] = wrong
    P = tables.parts(r)
    assert abs(tables.different_source(P, "s1") - 2 / 3) < 1e-9


def test_mark_four_needs_the_interval_to_clear_zero():
    tuning = {"threshold": {"s1": {"threshold": 0.5}}}
    export = {"teacher": {"megabytes": 1200.0, "seconds_median": 1.0, "largest_softmax_difference_from_pytorch": 1e-6},
              "s1": {"megabytes": 20.0, "seconds_median": 0.02, "largest_softmax_difference_from_pytorch": 1e-6}}
    r = fake_result(s1_right=0.92)
    for s in r["sets"].values():              # S0 is wrong on other photos than S1 (the first ten of each hundred)
        labels = np.asarray(s["labels"])
        guess = np.where(np.arange(len(labels)) % 100 >= 10, labels, (labels + 1) % 3)
        s["probabilities"]["s0"] = onehot(guess).round(5).tolist()
    text = tables.marks(tables.parts(r), export, tuning)
    row = [l for l in text.split("\n") if l.startswith("| 4. ")][0]
    assert "**missed**" in row


def test_mark_nine_looks_only_at_low_camera_pitch():
    r = fake_result()
    r["sets"]["scan"]["extra"]["pitch"] = [-80.0] * 10 + [-40.0] * 70 + [-10.0] * 20
    p = np.array(r["sets"]["scan"]["probabilities"]["s1"])
    p[80:] = onehot(np.zeros(20, dtype=int))           # S1 is wrong on the 20 frames of low pitch only
    r["sets"]["scan"]["probabilities"]["s1"] = p.tolist()
    tuning = {"threshold": {"s1": {"threshold": 0.5}}}
    text = tables.marks(tables.parts(r), {}, tuning)
    row = [l for l in text.split("\n") if l.startswith("| 9. ")][0]
    assert "**missed**" in row and "(n = 20)" in row

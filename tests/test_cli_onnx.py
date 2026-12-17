import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from scene import room
from scene_router import CLASSES, cli
from scene_router.nets import Student
from scene_router.onnx_model import NOT_SURE, Router, softmax
import export_onnx


class Biased(torch.nn.Module):
    """A stand-in: the answer depends on the mean of the red channel only."""
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([[-4.0, 0.0, 4.0]]))

    def forward(self, x):
        return x[:, 0].mean(dim=(1, 2)).unsqueeze(1) * self.w + torch.tensor([[0.0, 0.2, 0.0]])


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m") / "m.onnx"
    export_onnx.export(Biased(), path)
    return path


def test_router_reads_a_photo(model_path):
    r = Router(model_path).read(room())
    assert r.best in CLASSES and abs(sum(r.probabilities.values()) - 1) < 1e-5 and not r.declined and r.label == r.best


def test_router_follows_the_brightness_it_was_built_on(model_path):
    router = Router(model_path)
    dark, bright = np.full((300, 300, 3), 10, np.uint8), np.full((300, 300, 3), 245, np.uint8)
    assert router.read(dark).best == "inside" and router.read(bright).best == "drone"
    blue = np.zeros((300, 300, 3), np.uint8)
    blue[:, :, 2] = 245
    assert router.read(blue).best == "inside"                 # no red: dark for this model


def test_cli_reads_colours_in_the_right_order(model_path, tmp_path, capsys):
    red, blue = np.zeros((100, 100, 3), np.uint8), np.zeros((100, 100, 3), np.uint8)
    red[:, :, 0], blue[:, :, 2] = 255, 255                      # RGB
    answers = {}
    for name, rgb in (("red", red), ("blue", blue)):
        p = tmp_path / f"{name}.png"
        cv2.imwrite(str(p), rgb[:, :, ::-1])                    # files are BGR for OpenCV
        assert cli.main([str(p), "--model", str(model_path), "--json"]) == 0
        answers[name] = json.loads(capsys.readouterr().out)["probabilities"]
        assert all(abs(answers[name][c] - v) < 1e-3 for c, v in Router(model_path).read(rgb).probabilities.items())
    assert answers["red"] != answers["blue"]


def test_threshold_declines_and_reports_the_best_guess(model_path):
    grey = np.full((300, 300, 3), 118, np.uint8)
    sure = Router(model_path, threshold=0.0).read(grey)
    r = Router(model_path, threshold=0.999).read(grey)
    assert r.declined and r.label == NOT_SURE and r.best == sure.best


def test_threshold_is_read_from_the_json_beside_the_model(model_path, tmp_path):
    copy = tmp_path / "x.onnx"
    copy.write_bytes(model_path.read_bytes())
    (tmp_path / "x.json").write_text(json.dumps({"threshold": 0.77}))
    assert Router(copy).threshold == 0.77 and Router(copy, threshold=0.1).threshold == 0.1 and Router(model_path).threshold == 0.0


def test_export_agrees_with_pytorch_and_is_timed(model_path):
    info = export_onnx.check(Biased(), model_path, runs=3)
    assert info["largest_softmax_difference_from_pytorch"] < 1e-5 and info["seconds_median"] > 0


def test_the_real_student_exports(tmp_path):
    net = Student(pretrained=False).eval()
    export_onnx.export(net, tmp_path / "s.onnx")
    info = export_onnx.check(net, tmp_path / "s.onnx", runs=2)
    assert info["largest_softmax_difference_from_pytorch"] < 1e-3 and 10 < info["megabytes"] < 25


def test_softmax_sums_to_one():
    assert np.allclose(softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]])).sum(1), 1)


def test_cli_prints_one_line_per_photo(model_path, tmp_path, capsys):
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), room()[:, :, ::-1])
    assert cli.main([str(p), "--model", str(model_path)]) == 0
    out = capsys.readouterr().out
    assert str(p) in out and any(c in out for c in CLASSES)


def test_cli_json_and_decline(model_path, tmp_path, capsys):
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), np.full((200, 200, 3), 118, np.uint8))
    assert cli.main([str(p), "--model", str(model_path), "--json", "--threshold", "0.999"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["answer"] == NOT_SURE and d["most_likely"] in CLASSES and set(d["probabilities"]) == set(CLASSES)


def test_cli_unreadable_photo_gives_exit_one_and_continues(model_path, tmp_path, capsys):
    good, bad = tmp_path / "g.jpg", tmp_path / "bad.jpg"
    cv2.imwrite(str(good), room()[:, :, ::-1])
    bad.write_bytes(b"not a picture")
    assert cli.main([str(bad), str(good), "--model", str(model_path)]) == 1
    cap = capsys.readouterr()
    assert "cannot read" in cap.err and str(good) in cap.out


def test_cli_missing_model_gives_exit_one(tmp_path, capsys):
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), room())
    assert cli.main([str(p), "--model", str(tmp_path / "none.onnx")]) == 1
    assert "cannot load the model" in capsys.readouterr().err

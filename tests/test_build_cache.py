import json

import numpy as np

import build_cache
from scene import noise, room


def test_scan_meta_reads_pitch_and_altitude(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b'\xff\xd8 drone-dji:RelativeAltitude="+1.300" drone-dji:GimbalPitchDegree="-10.70" drone-dji:FlightPitchDegree="+1.30"' + b"\0" * 100)
    assert build_cache.scan_meta(p) == {"pitch": -10.7, "altitude": 1.3}
    q = tmp_path / "b.jpg"
    q.write_bytes(b"no metadata here")
    assert build_cache.scan_meta(q) == {}


def test_write_set_stores_pictures_and_meta(tmp_path):
    items = [{"id": "a", "label": 0, "source": "x", "group": "g", "path": "p"}, {"id": "b", "label": 2, "source": "y", "group": "h", "path": "q"}]
    imgs = {"a": room(300, 400), "b": noise(120, 90)}
    build_cache.write_set(tmp_path, "s", items, lambda it: (imgs[it["id"]], it["id"] == "a"))
    arr = np.load(tmp_path / "s.npy")
    meta = json.loads((tmp_path / "s.json").read_text())
    assert arr.shape == (2, 256, 256, 3) and [m["label"] for m in meta] == [0, 2]
    assert meta[0]["px_height"] == 300 and meta[1]["px_width"] == 90 and "path" not in meta[0]
    assert not np.array_equal(arr[1], build_cache.prep.centre_square(imgs["b"]))      # a photo that is not a small file goes through JPEG


def test_decode_reads_rgb_and_refuses_junk():
    import cv2
    import pytest
    red = np.zeros((20, 20, 3), np.uint8)
    red[:, :, 0] = 255
    ok, buf = cv2.imencode(".png", red[:, :, ::-1])
    assert build_cache.decode(buf.tobytes())[0, 0].tolist() == [255, 0, 0]
    with pytest.raises(ValueError):
        build_cache.decode(b"junk")


def test_sets_read_back(tmp_path):
    import _data
    items = [{"id": str(i), "label": i % 3, "source": "s" if i < 3 else "t", "group": "g", "path": "p"} for i in range(6)]
    build_cache.write_set(tmp_path, "z", items, lambda it: (room(256, 256, int(it["id"])), True))
    s = _data.Set(tmp_path, "z")
    assert len(s) == 6 and s.subset(source="t").tolist() == [3, 4, 5] and s.subset(label=1).tolist() == [1, 4]
    assert s.inputs(np.array([0, 1])).shape == (2, 3, 224, 224)

import numpy as np
import pytest

from scene_router import labels
import _split

IO = "/a/airfield 2\n/a/airplane_cabin 1\n/b/bakery/shop 1\n/a/apartment_building/outdoor 2\n"


def test_places_io_labels_parse():
    m = labels.places_io_labels(IO)
    assert m == {"airfield": 1, "airplane cabin": 0, "bakery shop": 0, "apartment building outdoor": 1}
    assert labels.places_ids(IO) == [1, 0, 0, 1]


def test_places_io_refuses_unknown_value():
    with pytest.raises(ValueError):
        labels.places_io_labels("/a/x 3\n")


def test_sun_label_rules():
    m = labels.places_io_labels(IO)
    assert labels.sun_label("bakery shop", m) == 0                 # exact name of a Places365 category
    assert labels.sun_label("airfield", m) == 1
    assert labels.sun_label("cathedral indoor", m) == 0            # ends in indoor
    assert labels.sun_label("elevator interior", m) == 0
    assert labels.sun_label("cathedral outdoor", m) == 1
    assert labels.sun_label("covered bridge exterior", m) == 1
    assert labels.sun_label("abbey", m) is None                    # cannot be told from the rules
    assert labels.sun_label("  Airfield ", m) == 1


def test_exact_name_wins_over_the_ending():
    assert labels.sun_label("lobby indoor", {"lobby indoor": 1}) == 1


def test_bucket_is_stable_and_spread():
    assert _split.bucket("x") == _split.bucket("x")
    b = [_split.bucket(f"item{i}") for i in range(5000)]
    assert min(b) == 0 and max(b) == 99 and 2200 < sum(x < 50 for x in b) < 2800


def test_drone_sides_have_the_stated_shares():
    sides = [_split.drone_side(f"g{i}") for i in range(10000)]
    share = {s: sides.count(s) / len(sides) for s in ("train", "tune", "test")}
    assert 0.06 < share["tune"] < 0.14 and 0.16 < share["test"] < 0.24 and 0.64 < share["train"] < 0.76


def test_a_group_is_always_on_one_side():
    assert len({_split.drone_side("visdrone-0000123") for _ in range(5)}) == 1


def test_take_is_deterministic_and_capped():
    items = [{"id": f"a{i}"} for i in range(100)]
    a, b = _split.take(items, 10), _split.take(list(reversed(items)), 10)
    assert a == b and len(a) == 10
    assert len(_split.take(items[:3], 10)) == 3


def test_drone_group_parses_both_sources():
    assert _split.drone_group("data/0000001_02999_d_0000005.jpg") == ("visdrone-0000001_02999_d_0000005", "visdrone-0000001")
    assert _split.drone_group("images/test/seq21_000100.png") == ("uavid-seq21_000100", "uavid-seq21")

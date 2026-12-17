"""Which photo goes where. Every choice is a hash of a name or an id, never of what is in the photo."""
from __future__ import annotations

import hashlib

TRAIN_PER_CLASS, TUNE_PER_CLASS, TEST_PER_CLASS = 5400, 600, 1000


def bucket(text: str) -> int:
    """A number from 0 to 99 that depends only on the text."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) % 100


def order_key(text: str) -> str:
    return hashlib.sha1(("order:" + text).encode()).hexdigest()


def drone_side(group: str) -> str:
    """Which side a group of drone photos (one video sequence) belongs to: 10 per cent tune, 20 per cent test."""
    b = bucket("drone:" + group)
    return "tune" if b < 10 else "test" if b < 30 else "train"


def block_side(block: str) -> str:
    """Places365 blocks of 100 photos: about one in ten goes to tuning."""
    return "tune" if bucket("block:" + block) < 10 else "train"


def take(items: list[dict], cap: int) -> list[dict]:
    """The first `cap` items in hash order of their ids."""
    return sorted(items, key=lambda it: order_key(it["id"]))[:cap]


def drone_group(name: str) -> tuple[str, str]:
    """(id, group) of a VisDrone file (`data/0000001_02999_d_0000005.jpg`) or a UAVid file (`images/test/seq21_000000.png`)."""
    stem = name.rsplit("/", 1)[1].rsplit(".", 1)[0]
    if name.startswith("data/"):
        return "visdrone-" + stem, "visdrone-" + stem.split("_")[0]
    return "uavid-" + stem, "uavid-" + stem.split("_")[0]

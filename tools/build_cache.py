"""Make the caches of prepared photos (256 by 256, one file per set) from the downloaded files.

    python tools/build_cache.py --raw RAW --out CACHE --part train      # training and tuning photos
    python tools/build_cache.py --raw RAW --out CACHE --part test       # every test set (run only after the freeze)

`train` reads blocks of Places365 training photos over HTTP and the VisDrone and UAVid files of RAW. `test` reads the
Places365 validation photos, the drone test groups, SUN397 (over HTTP), MIT Indoor 67 and the drone scans of RAW. See
PROTOCOL.md for which photos are taken. Each set becomes `<set>.npy` (N by 256 by 256 by 3, bytes) and `<set>.json`.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scene_router import labels, prep  # noqa: E402
from _revisions import PLACES365_COMMIT, REV  # noqa: E402
from _split import TEST_PER_CLASS, TRAIN_PER_CLASS, TUNE_PER_CLASS, block_side, order_key, take  # noqa: E402

HERE = Path(__file__).resolve().parent
PLACES_TRAIN = "https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px/resolve/" + REV["ljnlonoljpiljm/places365-256px"] + "/{}"
SUN_TEST = "https://huggingface.co/datasets/tanganke/sun397/resolve/" + REV["tanganke/sun397"] + "/{}"
SUN_NAMES = "https://huggingface.co/datasets/tanganke/sun397/raw/" + REV["tanganke/sun397"] + "/README.md"
IO_URL = "https://raw.githubusercontent.com/CSAILVision/places365/" + PLACES365_COMMIT + "/IO_places365.txt"
SUN_PER_CATEGORY = {labels.INSIDE: 8, labels.OUTSIDE: 6}
CLASS_OF = {"inside": 0, "outside": 1, "drone": 2}


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode a photo")
    return img[:, :, ::-1].copy()


def write_set(out: Path, name: str, items: list[dict], loader) -> None:
    """items: dicts with id, label, source, group and what `loader(item)` needs. Writes name.u8 and name.json."""
    out.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.uint8, shape=(len(items), prep.CANVAS, prep.CANVAS, 3)) if items else None
    meta = []

    def work(it):
        rgb, small = loader(it)
        h, w = rgb.shape[:2]
        return prep.prepare(rgb, already_small_jpeg=small), (h, w)

    with ThreadPoolExecutor(6) as ex:
        for i, (it, (sq, (h, w))) in enumerate(zip(items, ex.map(work, items))):
            mm[i] = sq
            meta.append({k: v for k, v in it.items() if k not in ("data", "path", "ref")} | {"px_height": h, "px_width": w})
            if (i + 1) % 1000 == 0:
                print(f"{name}: {i + 1}/{len(items)}", flush=True)
    if mm is not None:
        mm.flush()
    (out / f"{name}.json").write_text(json.dumps(meta) + "\n")
    counts = {c: sum(m["label"] == v for m in meta) for c, v in CLASS_OF.items()}
    print(name, len(meta), counts, flush=True)


# ---- Places365 training photos over HTTP -------------------------------------------------------------------------

def places_blocks(shards: list[str]) -> list[tuple[str, int, int]]:
    """(file, row group, category) for the first block of 100 photos of each category that holds one category only."""
    import pyarrow.parquet as pq
    import _remote

    def footer(fname):
        md = pq.ParquetFile(_remote.RangeFile(PLACES_TRAIN.format(fname))).metadata
        li = [md.schema.column(i).name for i in range(md.num_columns)].index("label")
        return fname, [(g, md.row_group(g).column(li).statistics, md.row_group(g).num_rows) for g in range(md.num_row_groups)]

    with ThreadPoolExecutor(6) as ex:
        footers = list(ex.map(footer, shards))
    first: dict[int, tuple[str, int]] = {}
    for fname, groups in footers:
        for g, st, n in groups:
            if st.min == st.max and n == 100 and st.min not in first:
                first[st.min] = (fname, g)
    return [(f, g, c) for c, (f, g) in sorted(first.items())]


def build_train(raw: Path, out: Path, sources: dict, args_places_only: bool = False) -> None:
    import pyarrow.parquet as pq
    import _remote

    io = labels.places_ids(urllib.request.urlopen(IO_URL, timeout=60).read().decode())
    blocks = places_blocks([f["name"] for f in sources["places_train"]["files"]])
    print(len(blocks), "Places365 blocks", flush=True)
    by_file: dict[str, list[tuple[int, int]]] = {}
    for f, g, c in blocks:
        by_file.setdefault(f, []).append((g, c))

    def read(fname):
        pf = pq.ParquetFile(_remote.RangeFile(PLACES_TRAIN.format(fname)))
        rows = []
        for g, c in by_file[fname]:
            t = pf.read_row_group(g, columns=["image"])
            for k, img in enumerate(t.column("image").to_pylist()):
                rows.append({"id": f"places-{c}-{g}-{fname[-24:-8]}-{k}", "data": img["bytes"], "label": io[c], "source": "places_train",
                             "group": f"{c}-{fname}-{g}", "category": c, "side": block_side(f"{c}-{fname}-{g}")})
        return rows

    saved = raw / "places_pool.pkl"       # the photos read over HTTP are kept here, so that a second run does not read them again
    pool: list[dict] = []
    if saved.exists():
        pool = pickle.loads(saved.read_bytes())
    else:
        with ThreadPoolExecutor(5) as ex:
            for rows in ex.map(read, sorted(by_file)):
                pool += rows
                print(f"places: {len(pool)} photos read", flush=True)
        saved.write_bytes(pickle.dumps(pool))
    items = {"train": [], "tune": []}
    for side, cap in (("train", TRAIN_PER_CLASS), ("tune", TUNE_PER_CLASS)):
        for cls in (labels.INSIDE, labels.OUTSIDE):
            items[side] += take([it for it in pool if it["side"] == side and it["label"] == cls], cap)

    if args_places_only:
        return
    drone = drone_items(raw, sources, {"train", "tune"})
    for side, cap in (("train", TRAIN_PER_CLASS), ("tune", TUNE_PER_CLASS)):
        items[side] += take([it for it in drone if it["side"] == side], cap)
    for side in ("train", "tune"):
        write_set(out, side, items[side], lambda it: (decode(it["data"]) if "data" in it else decode(Path(it["path"]).read_bytes()), it["source"] == "places_train"))


def drone_items(raw: Path, sources: dict, sides: set[str]) -> list[dict]:
    """The drone photos of VisDrone and UAVid that tools/list_sources.py chose, on the given sides."""
    items = []
    for name in ("visdrone", "uavid"):
        for e in sources[name]["files"]:
            if e["side"] in sides:
                items.append({"id": e["id"], "path": str(raw / name / e["name"]), "label": 2, "source": name, "group": e["group"], "side": e["side"]})
    return items


# ---- test sets ----------------------------------------------------------------------------------------------------

def build_test(raw: Path, out: Path, sources: dict, args_download_only: bool = False) -> None:
    if args_download_only:
        return build_sun(raw, out, sources, True)
    # same source: Places365 validation (official list), drone test groups
    same = []
    for e in sources["places_val"]["files"]:
        same.append({"id": "placesval-" + Path(e["name"]).stem, "path": str(raw / "places_val" / e["name"]), "label": e["io"] - 1, "source": "places_val",
                     "group": e["name"].split("/")[1], "category": e["name"].split("/")[1]})
    same += drone_items(raw, sources, {"test"})
    write_set(out, "same", same, lambda it: (decode(Path(it["path"]).read_bytes()), it["source"] == "places_val"))

    # different source: MIT Indoor 67, the drone scans
    mit = [{"id": "mit-" + Path(e["name"]).stem, "path": str(raw / "mit_indoor" / e["name"]), "label": 0, "source": "mit_indoor", "group": Path(e["name"]).parent.name}
           for e in sources["mit_indoor"]["files"]]
    write_set(out, "mit", mit, lambda it: (decode(Path(it["path"]).read_bytes()), False))
    scan = [{"id": "scan-" + e["name"].replace("/", "-"), "path": str(raw / "drone_scans" / e["name"]), "label": 2, "source": "drone_scans",
             "group": e["name"].split("/")[0], **scan_meta(raw / "drone_scans" / e["name"])} for e in sources["drone_scans"]["files"]]
    write_set(out, "scan", scan, lambda it: (decode(Path(it["path"]).read_bytes()), False))

    build_sun(raw, out, sources, False)


def build_sun(raw: Path, out: Path, sources: dict, args_download_only: bool) -> None:
    """Different source: SUN397 test photos, read over HTTP."""
    import pyarrow.parquet as pq
    import _remote
    places = labels.places_io_labels(urllib.request.urlopen(IO_URL, timeout=60).read().decode())
    names = dict((int(a), b.strip()) for a, b in re.findall(r"^\s+'(\d+)': (.+)$", urllib.request.urlopen(
        SUN_NAMES, timeout=60).read().decode(), re.M))
    wanted = {c: labels.sun_label(n, places) for c, n in names.items()}
    wanted = {c: v for c, v in wanted.items() if v is not None}
    print("SUN397 categories kept:", {k: sum(v == k for v in wanted.values()) for k in (0, 1)}, flush=True)

    def read(fname):
        pf = pq.ParquetFile(_remote.RangeFile(SUN_TEST.format(fname)))
        md = pf.metadata
        li = [md.schema.column(i).name for i in range(md.num_columns)].index("label")
        rows = []
        for g in range(md.num_row_groups):
            st = md.row_group(g).column(li).statistics
            if not any(c in wanted for c in range(st.min, st.max + 1)):
                continue
            t = pf.read_row_group(g, columns=["image", "label"])
            block = []
            for k, (img, lab) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
                if lab in wanted:
                    block.append({"id": f"sun-{fname[-24:-8]}-{g}-{k}", "data": img["bytes"], "label": wanted[lab], "source": "sun397", "group": f"cat{lab}", "category": lab})
            # keep only what the choice below can use (the first photos of each category in hash order), so that the pool stays small
            for cat in {b["category"] for b in block}:
                mine = sorted((b for b in block if b["category"] == cat), key=lambda b: order_key(b["id"]))
                rows += mine[:SUN_PER_CATEGORY[mine[0]["label"]]]
        return rows

    saved = raw / "sun_pool.pkl"          # the photos read over HTTP are kept here, so that a second run does not read them again
    pool = []
    if saved.exists():
        pool = pickle.loads(saved.read_bytes())
    else:
        with ThreadPoolExecutor(4) as ex:
            for rows in ex.map(read, [f["name"] for f in sources["sun397_test"]["files"]]):
                pool += rows
                print(f"sun397: {len(pool)} photos read", flush=True)
        saved.write_bytes(pickle.dumps(pool))
    if args_download_only:
        return
    picked = []
    for cls in (labels.INSIDE, labels.OUTSIDE):
        per: dict[int, int] = {}
        chosen = []
        for it in sorted((i for i in pool if i["label"] == cls), key=lambda i: order_key(i["id"])):
            if per.get(it["category"], 0) < SUN_PER_CATEGORY[cls]:
                per[it["category"]] = per.get(it["category"], 0) + 1
                chosen.append(it)
        picked += take(chosen, TEST_PER_CLASS)
    write_set(out, "sun", picked, lambda it: (decode(it["data"]), False))


def scan_meta(path: Path) -> dict:
    """Camera pitch and height above take-off from the XMP text of a DJI photo (the first 64 kB of the file)."""
    head = path.read_bytes()[:65536].decode("latin-1")
    out = {}
    for key, name in (("GimbalPitchDegree", "pitch"), ("RelativeAltitude", "altitude")):
        m = re.search(rf'{key}="([-+0-9.]+)"', head)
        if m:
            out[name] = float(m.group(1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["train", "test"], required=True)
    ap.add_argument("--sun-download-only", action="store_true", help="only read the SUN397 photos over HTTP and keep them in RAW (a later run uses them)")
    ap.add_argument("--places-only", action="store_true", help="only read the Places365 blocks and keep them in RAW (a later run uses them)")
    args = ap.parse_args()
    sources = json.loads((HERE / "sources.json").read_text())
    if args.part == "train":
        build_train(Path(args.raw), Path(args.out), sources, args.places_only)
    else:
        build_test(Path(args.raw), Path(args.out), sources, args.sun_download_only)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    raise SystemExit(main())

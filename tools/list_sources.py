"""Write tools/sources.json: which files of which public datasets the tools read, with the SHA-256 that the Hugging Face
file list gives for each large file.

    python tools/list_sources.py

This reads file lists only, no photo. Which photos are taken is fixed here by a rule on the file name (a hash), never
by what is in the photo. Needs network, standard library only.
"""
from __future__ import annotations

import hashlib
import sys
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _split  # noqa: E402
from _revisions import PLACES365_COMMIT, REV  # noqa: E402
API = "https://huggingface.co/api/datasets/{}/revision/{}?blobs=true"
UA = {"User-Agent": "scene-router-fetch/0.1"}

N_VAL = 1000          # Places365 validation photos per class (inside, outside) for the same-source test
N_MIT = 400           # MIT Indoor 67 test photos
UAVID_STEP = 3        # every third UAVid frame, to keep the download to about 2 GB
FLAT_STEP, SHINGLE_STEP = 16, 10    # every 16th frame of the first building, every 10th of the second


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def listing(repo: str) -> list[dict]:
    return json.loads(get(API.format(repo, REV[repo])))["siblings"]


def key(name: str) -> str:
    return hashlib.sha1(name.encode()).hexdigest()


def entry(s: dict) -> dict:
    out = {"name": s["rfilename"], "bytes": s.get("size")}
    if s.get("lfs"):
        out["sha256"] = s["lfs"]["sha256"]
    return out


def io_labels() -> dict[str, int]:
    """Places365 category folder -> 1 inside, 2 outside, from the official list (the folder has "-" for "/")."""
    text = get(f"https://raw.githubusercontent.com/CSAILVision/places365/{PLACES365_COMMIT}/IO_places365.txt").decode()
    out = {}
    for line in text.split("\n"):
        if line.strip():
            path, io = line.split()
            out[path.split("/", 2)[2].replace("/", "-")] = int(io)
    return out


def main() -> int:
    sources: dict = {}
    # Places365 validation, one file per photo, in a folder per category
    io = io_labels()
    val = [s for s in listing("rumenguin/places365-val") if s["rfilename"].startswith("images/")]
    chosen = []
    for cls in (1, 2):
        pool = sorted((s for s in val if io[s["rfilename"].split("/")[1]] == cls), key=lambda s: key(s["rfilename"]))
        chosen += [{**entry(s), "io": cls} for s in pool[:N_VAL]]
    sources["places_val"] = {"repo": "rumenguin/places365-val", "photos_in_repo": len(val), "files": chosen}
    # drone photos for training, tuning and the same-source test: VisDrone2019-DET and every third UAVid frame, grouped by
    # video sequence, the part of each side taken by hash order (see _split.py)
    vis = [s for s in listing("Voxel51/VisDrone2019-DET") if s["rfilename"].startswith("data/")]
    uav = sorted((s for s in listing("dronefreak/UAVid-2020") if s["rfilename"].startswith("images/")), key=lambda s: s["rfilename"])[::UAVID_STEP]
    pool = []
    for repo_tag, files in (("visdrone", vis), ("uavid", uav)):
        for s in files:
            pid, group = _split.drone_group(s["rfilename"])
            pool.append({**entry(s), "id": pid, "group": group, "side": _split.drone_side(group), "set": repo_tag})
    caps = {"train": _split.TRAIN_PER_CLASS, "tune": _split.TUNE_PER_CLASS, "test": _split.TEST_PER_CLASS}
    keep = [it for side, cap in caps.items() for it in _split.take([i for i in pool if i["side"] == side], cap)]
    sources["visdrone"] = {"repo": "Voxel51/VisDrone2019-DET", "files_in_repo": len(vis), "files": [i for i in keep if i["set"] == "visdrone"]}
    sources["uavid"] = {"repo": "dronefreak/UAVid-2020", "files_in_repo": len(uav), "files": [i for i in keep if i["set"] == "uavid"]}
    scan = [s for s in listing("Matt1up/drone-building-scans") if "/images/" in s["rfilename"]]
    flat = sorted((s for s in scan if s["rfilename"].startswith("flat-roof/")), key=lambda s: s["rfilename"])
    shingle = sorted((s for s in scan if s["rfilename"].startswith("shingle-roof/")), key=lambda s: s["rfilename"])
    sel = [entry(s) for s in (flat[::FLAT_STEP] + shingle[::SHINGLE_STEP])]
    sources["drone_scans"] = {"repo": "Matt1up/drone-building-scans", "frames_in_repo": len(scan), "files": sel}
    mit_repo = "u5753411/MIT-Indoor-Scenes"
    test_names = [n.strip() for n in get(f"https://huggingface.co/datasets/{mit_repo}/resolve/{REV[mit_repo]}/TestImages.txt").decode().split("\n") if n.strip()]
    by_name = {s["rfilename"]: s for s in listing(mit_repo)}
    pick = sorted(test_names, key=key)[:N_MIT]
    sources["mit_indoor"] = {"repo": mit_repo, "test_list_size": len(test_names),
                             "files": [entry(by_name["indoorCVPR_09/Images/" + n]) for n in pick]}
    for repo, tag, n in (("ljnlonoljpiljm/places365-256px", "places_train", 39), ("tanganke/sun397", "sun397_test", 18)):
        sib = listing(repo)
        pq = [entry(s) for s in sib if s["rfilename"].endswith(".parquet") and ("train" in s["rfilename"] if tag == "places_train" else "test" in s["rfilename"])]
        sources[tag] = {"repo": repo, "files": pq}
    (HERE / "sources.json").write_text(json.dumps(sources, indent=1) + "\n")
    print({k: len(v["files"]) for k, v in sources.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

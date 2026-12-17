"""Download the photos that tools/sources.json lists, with a SHA-256 check where the file list gives one.

    python tools/fetch.py --out RAW --sets visdrone uavid places_val drone_scans mit_indoor

Sets: places_val (Places365 validation photos, the same-source test), visdrone, uavid (drone photos for training and
the same-source test), drone_scans (drone photos of two buildings, a different source), mit_indoor (a different
source of inside photos). The large parquet files of Places365 (training) and SUN397 (a different source) are not
downloaded whole: tools/build_cache.py reads the parts it needs over HTTP.
Every copy is read at the fixed revision of tools/_revisions.py. Files already present with the right hash are skipped. Waits are short because the host is the Hugging Face mirror.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _revisions import REV

HERE = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/{0}/resolve/{rev}/{1}"
UA = {"User-Agent": "scene-router-fetch/0.1"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(repo: str, entry: dict, out: Path, retries: int = 6) -> tuple[str, str]:
    dest = out / entry["name"]
    if dest.exists() and (entry.get("sha256") is None or sha256_of(dest) == entry["sha256"]) and dest.stat().st_size == entry.get("bytes", dest.stat().st_size):
        return entry["name"], "have"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL.format(repo, urllib.parse.quote(entry["name"]), rev=REV[repo])
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r, open(dest, "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if entry.get("sha256") and sha256_of(dest) != entry["sha256"]:
                raise OSError("SHA-256 differs")
            return entry["name"], "ok"
        except OSError as e:
            if attempt == retries - 1:
                dest.unlink(missing_ok=True)
                return entry["name"], f"failed: {e}"
            time.sleep(3 * (attempt + 1))
    return entry["name"], "failed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    sources = json.loads((HERE / "sources.json").read_text())
    bad = 0
    for name in args.sets:
        spec = sources[name]
        out = Path(args.out) / name
        files = spec["files"]
        done = 0
        with ThreadPoolExecutor(args.threads) as ex:
            for fname, status in ex.map(lambda e: fetch_one(spec["repo"], e, out), files):
                done += 1
                if status.startswith("failed"):
                    bad += 1
                    print(fname, status, flush=True)
                if done % 200 == 0:
                    print(f"{name}: {done}/{len(files)}", flush=True)
        print(f"{name}: {len(files)} files in {out}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

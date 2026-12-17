import hashlib

import fetch


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def serve(tmp_path, monkeypatch, files: dict):
    src = tmp_path / "src"
    for name, data in files.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(data)
    monkeypatch.setattr(fetch, "URL", src.as_uri() + "/{1}")
    monkeypatch.setitem(fetch.REV, "repo", "test")


def test_a_good_download_is_kept_and_a_second_run_skips_it(tmp_path, monkeypatch):
    serve(tmp_path, monkeypatch, {"d/a.jpg": b"abc"})
    out = tmp_path / "out"
    entry = {"name": "d/a.jpg", "bytes": 3, "sha256": sha(b"abc")}
    assert fetch.fetch_one("repo", entry, out) == ("d/a.jpg", "ok")
    assert (out / "d" / "a.jpg").read_bytes() == b"abc"
    assert fetch.fetch_one("repo", entry, out) == ("d/a.jpg", "have")


def test_a_file_with_the_wrong_hash_is_refused_and_removed(tmp_path, monkeypatch):
    serve(tmp_path, monkeypatch, {"a.jpg": b"abc"})
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    status = fetch.fetch_one("repo", {"name": "a.jpg", "bytes": 3, "sha256": sha(b"other")}, tmp_path / "out", retries=2)
    assert status[1].startswith("failed") and not (tmp_path / "out" / "a.jpg").exists()


def test_a_damaged_local_copy_is_downloaded_again(tmp_path, monkeypatch):
    serve(tmp_path, monkeypatch, {"a.jpg": b"abc"})
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.jpg").write_bytes(b"xyz")
    assert fetch.fetch_one("repo", {"name": "a.jpg", "bytes": 3, "sha256": sha(b"abc")}, out)[1] == "ok"
    assert (out / "a.jpg").read_bytes() == b"abc"


def test_a_missing_remote_file_fails_without_a_traceback(tmp_path, monkeypatch):
    serve(tmp_path, monkeypatch, {})
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    assert fetch.fetch_one("repo", {"name": "none.jpg", "bytes": 3, "sha256": sha(b"abc")}, tmp_path / "out", retries=2)[1].startswith("failed")


def test_every_copy_is_read_at_a_fixed_revision():
    import json

    import build_cache
    import list_sources
    sources = json.loads((fetch.HERE / "sources.json").read_text())
    assert all(len(fetch.REV[s["repo"]]) == 40 for s in sources.values())
    for url in (fetch.URL, build_cache.PLACES_TRAIN, build_cache.SUN_TEST, build_cache.SUN_NAMES, build_cache.IO_URL):
        assert "/main/" not in url and "/master/" not in url, url
    assert "{rev}" in fetch.URL and "/revision/" in list_sources.API

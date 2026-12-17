"""A read-only file that fetches byte ranges over HTTP, so that parts of a large parquet file can be read without
downloading all of it."""
from __future__ import annotations

import io
import time
import urllib.request


class RangeFile(io.RawIOBase):
    def __init__(self, url: str, retries: int = 5):
        self.url, self.retries, self.pos = url, retries, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "scene-router-fetch/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if self.pos >= end:
            return b""
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}", "User-Agent": "scene-router-fetch/0.1"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(3 * (attempt + 1))
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

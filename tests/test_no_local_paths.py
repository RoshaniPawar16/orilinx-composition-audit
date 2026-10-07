"""results/ must contain no local paths or usernames.

Scans every file under results/ (tracked or not): raw bytes of every file, the decompressed
content of .gz files, and the string columns and metadata of .parquet files.
Usage: python tests/test_no_local_paths.py   (exits non-zero and logs to NOTES.md on failure)
"""
from __future__ import annotations

import getpass
import gzip
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import RESULTS, fail_loudly                                        # noqa: E402

USER = getpass.getuser()
PATTERNS = [re.compile(rb"/Users/"), re.compile(rb"/home/[^/\s]+/"), re.compile(rb"scratch-workspaces"),
            re.compile(re.escape(USER.encode()), re.IGNORECASE)]


def blobs(path: Path):
    yield "raw", path.read_bytes()
    if path.suffix == ".gz":
        yield "gunzip", gzip.decompress(path.read_bytes())
    if path.suffix == ".parquet":
        t = pq.read_table(path)
        yield "schema-metadata", repr(t.schema.metadata).encode()
        for name in t.column_names:
            ty = t.schema.field(name).type
            if pa.types.is_string(ty) or pa.types.is_large_string(ty):
                yield f"column:{name}", "\n".join(map(str, t.column(name).to_pylist())).encode()


def test_no_local_paths() -> list[str]:
    hits, n = [], 0
    for p in sorted(RESULTS.rglob("*")):
        if not p.is_file():
            continue
        n += 1
        for where, data in blobs(p):
            for pat in PATTERNS:
                m = pat.search(data)
                if m:
                    ctx = data[max(0, m.start() - 30): m.end() + 30].decode(errors="replace")
                    hits.append(f"{p.relative_to(RESULTS.parent)} [{where}]: …{ctx}…")
    assert not hits, "local paths/usernames found:\n" + "\n".join(hits)
    return [f"{n} files under results/ scanned; no /Users/, /home/<user>/, scratch paths or the username '{USER}'"]


@fail_loudly
def main() -> None:
    for line in test_no_local_paths():
        print("[PASS]", line)


if __name__ == "__main__":
    main()

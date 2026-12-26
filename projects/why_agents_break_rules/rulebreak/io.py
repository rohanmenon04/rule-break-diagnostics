from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    """All complete rows. A last line cut off by an interruption is ignored (append_jsonl then removes it)."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().split("\n")  # the last element is "" when the file ends properly
    return [json.loads(line) for line in lines[:-1] if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as f:
        end = f.seek(0, 2)
        if end:
            f.seek(0)
            keep = f.read().rfind(b"\n") + 1 if not _ends_with_newline(f, end) else end
            f.truncate(keep)
        f.seek(0, 2)
        f.write("".join(json.dumps(r) + "\n" for r in rows).encode())


def _ends_with_newline(f, end: int) -> bool:
    f.seek(end - 1)
    last = f.read(1)
    f.seek(0)
    return last == b"\n"


def file_hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes() if p.exists() else b"missing")
        h.update(b"\0")
    return h.hexdigest()[:16]

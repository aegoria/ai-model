"""
storage.py
----------
where the models keep what they learned: json files, read and written here.

earlier versions used python pickles. opening one runs whatever code is in it, so anyone who could
write to the folder could run code as this service. those files are never opened. the model learns
again instead, which takes 50 events until it judges anything.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def write_json(path: str | Path, data) -> None:
    # written aside and swapped in, so a crash never leaves half a file
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, separators=(",", ":")))
    os.replace(temporary, path)


def read_json(path: str | Path):
    """none when there is no such file, a ValueError when it holds something else than json."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def append_line(path: str | Path, entry: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_lines(path: str | Path) -> list[dict]:
    if not Path(path).exists():
        return []
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue    # a crash can leave half a line
    return entries


def mention_pickles(folder: str | Path) -> None:
    """for whoever upgrades and wonders why the model starts from nothing."""
    left = sorted(p.name for p in Path(folder).glob("*.pkl"))
    if left:
        print(f"{folder} has models of an earlier version, saved as python pickles: {', '.join(left)}. "
              "opening a pickle can run code, so they are not used and the model learns again. you can delete them.")

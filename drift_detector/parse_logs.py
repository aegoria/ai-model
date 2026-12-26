"""
parse_logs.py
-------------
reads a windows audit log into a table with one row per event. understands .evtx files and json, as
one object per line, as one array, or inside the "stdout" of a wrapper, which is what
invoke-atomictest writes.

    python parse_logs.py Security.evtx      writes Security_parsed.csv
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET

import pandas as pd

NAMES = {
    "EventID": "event_id", "TimeCreated": "timestamp", "@timestamp": "timestamp", "Hostname": "computer",
    "Channel": "channel", "Level": "level", "Message": "message", "SourceName": "source_name",
}
NS = "{http://schemas.microsoft.com/win/2004/08/events/event}"


def parse_log(path: str) -> pd.DataFrame:
    kind = os.path.splitext(path)[1].lower()
    if kind == ".evtx":
        return parse_evtx(path)
    if kind in (".json", ".ndjson", ".log"):
        return parse_json(path)
    raise ValueError(f"cannot read a {kind or 'nameless'} file, only .evtx, .json, .ndjson and .log")


def parse_evtx(path: str) -> pd.DataFrame:
    from Evtx.Evtx import Evtx

    events, broken = [], 0
    with Evtx(path) as log:
        for record in log.records():
            try:
                events.append(_from_xml(record.xml()))
            except Exception:   # the library raises whatever it trips over, one bad record is not the end
                broken += 1
    if broken:
        print(f"  {broken} damaged records left out")
    return pd.DataFrame(events)


def _from_xml(text: str) -> dict:
    root = ET.fromstring(text)
    system = root.find(f"{NS}System")
    event = {
        "event_id": system.find(f"{NS}EventID").text,
        "timestamp": system.find(f"{NS}TimeCreated").attrib.get("SystemTime"),
        "computer": system.find(f"{NS}Computer").text,
        "channel": system.find(f"{NS}Channel").text,
        "level": system.find(f"{NS}Level").text,
    }
    for data in root.iterfind(f"{NS}EventData/{NS}Data"):
        if data.attrib.get("Name"):
            event[data.attrib["Name"]] = data.text
    return event


def parse_json(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        table = pd.DataFrame(_objects(f.read()))
    table = table.rename(columns=NAMES)
    # TimeCreated and @timestamp both became timestamp, the first one stays
    return table.loc[:, ~table.columns.duplicated()]


def _objects(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("["):
        try:
            return [o for o in json.loads(text) if isinstance(o, dict)]
        except json.JSONDecodeError:
            pass    # not an array after all, but maybe lines that start with a bracket
    found, broken = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            broken += 1
            continue
        if isinstance(entry, dict) and "stdout" in entry and entry.keys() <= {"returncode", "stdout", "stderr"}:
            found += _objects(str(entry["stdout"]))
        elif isinstance(entry, dict):
            found.append(entry)
    if broken:
        print(f"  {broken} lines are not json and were left out")
    return found


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python parse_logs.py <Security.evtx or audit.json>")
    events = parse_log(sys.argv[1])
    out = os.path.splitext(sys.argv[1])[0] + "_parsed.csv"
    events.to_csv(out, index=False)
    print(f"{len(events)} events written to {out}. columns: {', '.join(events.columns)}")

import Evtx.Evtx as evtx
import xml.etree.ElementTree as ET
import pandas as pd
import json
import os


# ---------------------------------------------------------------------------
# evtx parser (original)
# ---------------------------------------------------------------------------

def parse_evtx(filepath):
    """
    reads a .evtx file and returns a `DataFrame` of raw event dictionaries.
    """
    records = []
    with evtx.Evtx(filepath) as log:
        for record in log.records():
            try:
                xml_str = record.xml()
                root = ET.fromstring(xml_str)

                ns = "{http://schemas.microsoft.com/win/2004/08/events/event}"
                system = root.find(f"{ns}System")
                event_data = root.find(f"{ns}EventData")

                event = {
                    "event_id":  system.find(f"{ns}EventID").text,
                    "timestamp": system.find(f"{ns}TimeCreated").attrib.get("SystemTime"),
                    "computer":  system.find(f"{ns}Computer").text,
                    "channel":   system.find(f"{ns}Channel").text,
                    "level":     system.find(f"{ns}Level").text,
                }

                if event_data is not None:
                    for data in event_data.findall(f"{ns}Data"):
                        name = data.attrib.get("Name")
                        if name:
                            event[name] = data.text

                records.append(event)
            except Exception:
                continue

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# json / ndjson audit-log parser (new)
# ---------------------------------------------------------------------------

def parse_json(filepath):
    """
    reads a json audit-log file and returns a `DataFrame`.

    supports three common layouts automatically:
      1. newline-delimited json (ndjson) - one json object per line.
         e.g. {"`EventID`":4688,...}
              {"`EventID`":4624,...}

      2. a single json array at the top level.
         e.g. [{"`EventID`":4688,...}, {"`EventID`":4624,...}]

      3. a wrapper object whose value is an ndjson blob (e.g. invoke-`AtomicTest`
         output where stdout contains the real log lines).
         e.g. {"returncode":0,"stdout":"{...}\\r\\n{...}","stderr":""}
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()

    records = _parse_json_content(raw)

    df = pd.DataFrame(records)

    # normalise the most common field names to consistent lowercase aliases
    # so the rest of the pipeline can rely on them regardless of source format.
    column_map = {
        "EventID":     "event_id",
        "TimeCreated": "timestamp",
        "@timestamp":  "timestamp",
        "Hostname":    "computer",
        "Channel":     "channel",
        "Level":       "level",
        "Message":     "message",
        "SourceName":  "source_name",
    }
    df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

    # if both `TimeCreated` and @timestamp mapped to "timestamp", keep first non-null
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    return df


def _parse_json_content(raw: str) -> list:
    """
    try each supported layout in order and return a list of dicts.
    """
    raw = raw.strip()

    # --- layout 2: single json array ---
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict)]
        except json.JSONDecodeError:
            pass

    # --- layout 1 & 3: line-by-line ---
    lines = [l for l in raw.splitlines() if l.strip()]
    records = []
    malformed = 0

    for line in lines:
        line = line.strip()
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue

        if not isinstance(obj, dict):
            continue

        # layout 3 detection: wrapper object with an ndjson "stdout" field
        if set(obj.keys()) <= {"returncode", "stdout", "stderr"} and "stdout" in obj:
            inner_records = _parse_json_content(obj["stdout"])
            records.extend(inner_records)
        else:
            records.append(obj)

    if malformed:
        print(f"  [warn] Skipped {malformed} malformed line(s)")

    return records


# ---------------------------------------------------------------------------
# unified entry point
# ---------------------------------------------------------------------------

def parse_log(filepath):
    """
    auto-detects the file format (.evtx or .json/.ndjson/.log) and returns
    a normalised `DataFrame`.
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".evtx":
        print(f"  Detected format: Windows Event Log (.evtx)")
        return parse_evtx(filepath)
    elif ext in (".json", ".ndjson", ".log"):
        print(f"  Detected format: JSON audit log ({ext})")
        return parse_json(filepath)
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            "Expected .evtx, .json, .ndjson, or .log"
        )


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # accept a filepath argument or fall back to a sensible default
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        # change these defaults to match your environment
        filepath = "Security.evtx"

    print(f"Parsing {filepath} ...")
    df = parse_log(filepath)

    print(f"Parsed {len(df)} events")
    print(df.head())
    print("\nColumns found:", df.columns.tolist())

    out_csv = os.path.splitext(filepath)[0] + "_parsed.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")
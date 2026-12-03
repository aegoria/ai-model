"""
log_store.py
------------
persistent log store for accumulating audit events across many files/days.

why parquet?
  - columnar format: loading only the columns you need is 10-100× faster
    than csv for wide event `DataFrames`.
  - snappy compression reduces disk by ~3-5× vs raw json.
  - native pandas read with predicate pushdown (date-range filters).

directory layout
----------------
  store_root/
    2024-01-15/events.parquet
    2024-01-16/events.parquet
    ...
    baseline/          ← rolling n-day baseline used for model training
      baseline.parquet

usage
-----
  store = `LogStore`("./log_store")
  store.ingest("logs/audit_20240116.json")   # auto-partitions by date
  baseline = store.get_baseline(days=7)      # last 7 days
  live      = store.get_today()              # today's events so far
"""

from __future__ import annotations

import os
import glob
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

_FILE_EXT = ".csv"
_DATE_FMT         = "%Y-%m-%d"

# columns always kept regardless of source schema - keeps parquet files lean
_CORE_COLUMNS = [
    "timestamp", "event_id", "computer", "channel", "level", "source_name",
    "SubjectUserName", "TargetUserName", "NewProcessName", "ParentProcessName",
    "CommandLine", "ParentCommandLine",
]


# ---------------------------------------------------------------------------
# `LogStore`
# ---------------------------------------------------------------------------

class LogStore:
    """
    append-only log store that partitions events by utc date.

    parameters
    ----------
    root : str
        directory where partitioned parquet files are stored.
    keep_all_columns : bool
        if true, store every column from the source log.
        if false (default), store only _core_columns to save disk.
    """

    def __init__(self, root: str = "./log_store", keep_all_columns: bool = False):
        self.root            = Path(root)
        self.keep_all_columns = keep_all_columns
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------

    def ingest(self, source: str | pd.DataFrame) -> int:
        """
        parse and store a log file or `DataFrame`.

        automatically partitions events into per-day parquet files.
        events with missing timestamps are dropped.

        returns
        -------
        int : number of events stored
        """
        df = self._load_source(source)
        if df.empty:
            print("[LogStore] No events to ingest.")
            return 0

        df = self._normalise(df)
        df = df.dropna(subset=["timestamp"])

        stored = 0
        for date, group in df.groupby(df["timestamp"].dt.date):
            partition_dir  = self.root / date.strftime(_DATE_FMT)
            partition_dir.mkdir(exist_ok=True)
            partition_path = partition_dir / "events.csv"

            if partition_path.exists():
                existing = pd.read_parquet(partition_path)
                group    = pd.concat([existing, group], ignore_index=True)
                group    = group.drop_duplicates(subset=["timestamp", "event_id", "computer"])

            group.to_csv(partition_path, index=False)
            stored += len(group)

        print(f"[LogStore] Stored {len(df)} events across "
              f"{df['timestamp'].dt.date.nunique()} partition(s)")
        return len(df)

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------

    def get_date_range(
        self,
        start: str | datetime,
        end:   str | datetime,
    ) -> pd.DataFrame:
        """
        load events between start and end dates (inclusive).

        parameters
        ----------
        start / end : 'yyyy-mm-dd' string or datetime object
        """
        start_dt = _parse_date(start)
        end_dt   = _parse_date(end)
        frames   = []

        current = start_dt
        while current <= end_dt:
            path = self.root / current.strftime(_DATE_FMT) / "events.csv"
            if path.exists():
                frames.append(pd.read_csv(path, parse_dates=['timestamp']))
            current += timedelta(days=1)

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        print(f"[LogStore] Loaded {len(df)} events "
              f"({start_dt.date()} → {end_dt.date()})")
        return df

    def get_baseline(self, days: int = 7) -> pd.DataFrame:
        """
        return the last `days` days of events as a baseline `DataFrame`.
        excludes today (live data only goes in today's partition).
        """
        today     = datetime.now(timezone.utc).date()
        end_date  = today - timedelta(days=1)
        start_date = today - timedelta(days=days)
        return self.get_date_range(
            start_date.strftime(_DATE_FMT),
            end_date.strftime(_DATE_FMT),
        )

    def get_today(self) -> pd.DataFrame:
        """return all events ingested today."""
        today = datetime.now(timezone.utc).date().strftime(_DATE_FMT)
        return self.get_date_range(today, today)

    def available_dates(self) -> list[str]:
        """list all partition dates available in the store."""
        dirs = sorted([
            p.name for p in self.root.iterdir()
            if p.is_dir() and (p / "events.csv").exists()
        ])
        return dirs

    def store_size_mb(self) -> float:
        """total on-disk size of all parquet partitions in mb."""
        total = sum(
            p.stat().st_size
            for p in self.root.rglob("*.csv")
        )
        return round(total / 1_048_576, 2)

    def stats(self) -> pd.DataFrame:
        """per-day event count and file size summary."""
        rows = []
        for date_str in self.available_dates():
            path = self.root / date_str / "events.csv"
            df   = pd.read_csv(path, usecols=['event_id'])
            rows.append({
                "date":       date_str,
                "events":     len(df),
                "size_kb":    round(path.stat().st_size / 1024, 1),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _load_source(self, source: str | pd.DataFrame) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            return source.copy()
        # inline ndjson parse (mirrors parse_logs.py logic)
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
        lines = [l for l in raw.splitlines() if l.strip()]
        recs  = []
        for line in lines:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    recs.append(obj)
            except json.JSONDecodeError:
                continue
        return pd.DataFrame(recs)

    def _normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """standardise column names and types."""
        rename = {
            "EventID":     "event_id",
            "TimeCreated": "timestamp",
            "@timestamp":  "timestamp",
            "Hostname":    "computer",
            "Channel":     "channel",
            "Level":       "level",
            "SourceName":  "source_name",
            "Message":     "message",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]

        df["timestamp"] = pd.to_datetime(
            df.get("timestamp"), utc=True, errors="coerce"
        )
        df["event_id"] = pd.to_numeric(
            df.get("event_id", 0), errors="coerce"
        ).fillna(0).astype(int)

        if not self.keep_all_columns:
            keep = [c for c in _CORE_COLUMNS if c in df.columns]
            extra = [c for c in df.columns if c not in keep]
            # also keep any event-data columns not in core list
            keep += extra[:20]   # cap to avoid bloat
            df = df[list(dict.fromkeys(keep))]

        return df


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _parse_date(d: str | datetime) -> datetime:
    if isinstance(d, datetime):
        return d
    return datetime.strptime(d, _DATE_FMT).replace(tzinfo=timezone.utc)
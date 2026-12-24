"""
log_store.py
------------
windows events on disk, one csv per day, so the detectors can compare today with the days before.

    log_store/2026-12-01/events.csv
    log_store/2026-12-02/events.csv
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from features import in_order
from parse_logs import parse_log


class LogStore:
    def __init__(self, root: str = "./log_store"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def ingest(self, source: str | pd.DataFrame) -> int:
        """
        sorts events into their days and returns how many there were. events without a date are left
        out. the same file twice changes nothing.
        """
        events = parse_log(source) if isinstance(source, str) else source
        if events.empty:
            print("  no events in it")
            return 0
        if "timestamp" not in events.columns:
            raise ValueError("these events have no timestamp, not one of them could be stored")
        events = in_order(events).dropna(subset=["timestamp"])
        for day, group in events.groupby(events["timestamp"].dt.date):
            path = self._path(day)
            if path.exists():
                group = pd.concat([self._read(path), group], ignore_index=True)
            path.parent.mkdir(exist_ok=True)
            # compared as text, the way they are written: a number that went through a file is the same
            group[~group.astype("string").fillna("").duplicated()].to_csv(path, index=False)
        print(f"  {len(events)} events stored")
        return len(events)

    def get_date_range(self, start: str | date, end: str | date) -> pd.DataFrame:
        """everything from start to end, both included."""
        start, end = _day(start), _day(end)
        paths = [self._path(start + timedelta(days=n)) for n in range((end - start).days + 1)]
        frames = [self._read(path) for path in paths if path.exists()]
        return in_order(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()

    def get_baseline(self, days: int = 7) -> pd.DataFrame:
        """the days before today."""
        today = datetime.now(timezone.utc).date()
        return self.get_date_range(today - timedelta(days=days), today - timedelta(days=1))

    def get_today(self) -> pd.DataFrame:
        today = datetime.now(timezone.utc).date()
        return self.get_date_range(today, today)

    def available_dates(self) -> list[str]:
        return sorted(path.parent.name for path in self.root.glob("*/events.csv"))

    def stats(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"date": day, "events": len(self._read(self._path(day))), "kb": round(self._path(day).stat().st_size / 1024, 1)}
            for day in self.available_dates()
        ])

    def _path(self, day: str | date) -> Path:
        return self.root / str(day) / "events.csv"

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        # only an empty cell is missing. pandas would take a program called "null" for nothing, too
        events = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
        events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True, format="ISO8601")
        return events


def _day(value: str | date) -> date:
    return date.fromisoformat(value) if isinstance(value, str) else value

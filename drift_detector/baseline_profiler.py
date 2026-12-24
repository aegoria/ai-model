"""
baseline_profiler.py
--------------------
what each account usually does, over weeks: at which hours, with which programs, on which machines, how
often. drift_comparator.py measures newer days against it, long_term_monitor.py does so regularly.

    python baseline_profiler.py                      profiles from everything in ./log_store
    python baseline_profiler.py --until 2026-12-01   only up to a day you trust
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import build_all_features, in_order
from storage import mention_pickles, read_json, write_json

MIN_EVENTS = 10     # fewer than this say nothing about someone's habits
SAMPLE = 500        # values kept per number, to compare distributions with
NUMBERS = [
    "user_logon_rate_1h", "user_failed_logon_1h", "user_unique_hosts_1h", "user_priv_use_1h", "user_process_diversity",
    "cmdline_length", "cmdline_entropy", "suspicious_token_count", "src_out_degree_1h", "dst_in_degree_1h",
    "seconds_since_prev", "events_last_5min",
]
NAMES = ["NewProcessName", "ParentProcessName", "computer", "channel"]


@dataclass
class EntityProfile:
    name: str
    events: int
    first_day: str
    last_day: str
    hours: list[float]                                              # share of events per hour of the day
    weekdays: list[float]
    event_ids: dict[str, float]                                     # share per windows event id
    numbers: dict[str, dict] = field(default_factory=dict)          # feature: mean, std and a sample
    names: dict[str, dict[str, float]] = field(default_factory=dict)    # column: the 20 most common values


class BaselineProfiler:
    def __init__(self, profile_dir: str = "./profiles", min_events: int = MIN_EVENTS):
        self.path = Path(profile_dir) / "baseline_profiles.json"
        self.min_events = min_events
        self.profiles: dict[str, EntityProfile] = {}

    def fit(self, events: pd.DataFrame) -> "BaselineProfiler":
        table = with_features(events)
        groups = table.groupby(entity_column(table))
        self.profiles = {str(name): self._profile(str(name), group) for name, group in groups if len(group) >= self.min_events}
        print(f"  {len(self.profiles)} profiles, {len(groups) - len(self.profiles)} accounts had fewer than {self.min_events} events")
        return self

    @staticmethod
    def _profile(name: str, events: pd.DataFrame) -> EntityProfile:
        at = events["timestamp"].dropna()
        profile = EntityProfile(
            name=name, events=len(events), first_day=str(at.min().date()), last_day=str(at.max().date()),
            hours=shares(at.dt.hour, 24).tolist(), weekdays=shares(at.dt.day_of_week, 7).tolist(),
            event_ids={str(k): v for k, v in events["event_id"].value_counts(normalize=True).items()},
        )
        for column in (c for c in NUMBERS if c in events.columns):
            values = pd.to_numeric(events[column], errors="coerce").dropna().to_numpy(float)
            if len(values) >= 2:
                profile.numbers[column] = {
                    "mean": float(values.mean()), "std": float(values.std()), "sample": values[:SAMPLE].tolist(),
                }
        for column in (c for c in NAMES if c in events.columns):
            profile.names[column] = events[column].dropna().astype(str).value_counts(normalize=True).head(20).to_dict()
        return profile

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, {name: asdict(p) for name, p in self.profiles.items()})
        print(f"  profiles: {self.path}")

    def load(self) -> bool:
        saved = read_json(self.path)
        if saved is None:
            mention_pickles(self.path.parent)
            return False
        self.profiles = {name: EntityProfile(**p) for name, p in saved.items()}
        return True


def with_features(events: pd.DataFrame) -> pd.DataFrame:
    """the events in order of time, with everything features.py can say about them next to them."""
    events = in_order(events)
    return pd.concat([events, *build_all_features(events).values()], axis=1)


def entity_column(events: pd.DataFrame) -> str:
    for column in ("SubjectUserName", "user", "computer"):
        if column in events.columns:
            return column
    raise ValueError("these events name neither a user nor a computer")


def shares(values: pd.Series, bins: int) -> np.ndarray:
    counts = np.bincount(values, minlength=bins).astype(float)
    return counts / max(counts.sum(), 1)


if __name__ == "__main__":
    from log_store import LogStore

    p = argparse.ArgumentParser(description="learn what each account usually does", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--store-root", default="./log_store")
    p.add_argument("--profile-dir", default="./profiles")
    p.add_argument("--until", default=str(datetime.now(timezone.utc).date()), metavar="YYYY-MM-DD",
                   help="the last day to learn from")
    args = p.parse_args()

    store = LogStore(args.store_root)
    days = [day for day in store.available_dates() if day <= args.until]
    if not days:
        sys.exit(f"nothing stored in {args.store_root} up to {args.until}. store logs with batch_runner.py --ingest first")
    print(f"learning from {days[0]} to {days[-1]}")
    BaselineProfiler(args.profile_dir).fit(store.get_date_range(days[0], days[-1])).save()

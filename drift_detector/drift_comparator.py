"""
drift_comparator.py
-------------------
how far an account has moved from its own habits. a single odd event says little, but when the hours,
programs and machines of someone's whole day look different from the weeks before, that is a trend.

five things are compared with the profile and add up to a score from 0 to 1:

  hours, weekdays, kinds of event   the population stability index of the two distributions
  numbers (features.py)             a kolmogorov smirnov test, and how far the average moved
  names of programs and machines    the share that was never seen before
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from baseline_profiler import BaselineProfiler, EntityProfile, entity_column, shares, with_features

# a stability index under 0.1 is no change, from 0.2 on it is one, 0.35 is as bad as it is counted
PSI_CHANGED, PSI_WORST = 0.20, 0.35
KS_SIGNIFICANT = 0.05
AVERAGE_MOVED = 3.5     # standard errors
NEW_NAMES = 0.40        # share of names never seen before
LEVELS = [(0.65, "CRITICAL"), (0.40, "DRIFTING"), (0.20, "WATCH"), (0.0, "STABLE")]
CHANGED = ("WATCH", "DRIFTING", "CRITICAL")


@dataclass
class DriftReport:
    entity: str
    first_day: str
    last_day: str
    events: int
    score: float = 0.0
    level: str = "STABLE"
    drivers: list[str] = field(default_factory=list)    # what changed, in the order it was found
    notes: list[str] = field(default_factory=list)      # the same in words


class DriftComparator:
    def __init__(self, profiler: BaselineProfiler, min_events: int = 10):
        self.profiler = profiler
        self.min_events = min_events

    def compare(self, recent: pd.DataFrame) -> list[DriftReport]:
        """a report for everyone who has a profile and enough recent events, the biggest change first."""
        table = with_features(recent)
        reports = [
            self._compare(self.profiler.profiles[str(name)], events)
            for name, events in table.groupby(entity_column(table))
            if str(name) in self.profiler.profiles and len(events) >= self.min_events
        ]
        reports.sort(key=lambda r: -r.score)
        for r in reports:
            print(f"  {r.score:.3f} {r.level.lower():<9} {r.entity}" + (f": {', '.join(r.drivers[:3])}" if r.drivers else ""))
        return reports

    @staticmethod
    def _compare(baseline: EntityProfile, recent: pd.DataFrame) -> DriftReport:
        at = recent["timestamp"].dropna()
        report = DriftReport(baseline.name, str(at.min().date()), str(at.max().date()), len(recent))
        score = 0.0

        def changed(driver: str, note: str) -> None:
            if driver not in report.drivers:
                report.drivers.append(driver)
            report.notes.append(note)

        ids = {str(k): v for k, v in recent["event_id"].value_counts(normalize=True).items()}
        kinds = sorted(baseline.event_ids.keys() | ids.keys())
        for driver, weight, before, now in (
            ("hour_of_day", 0.15, baseline.hours, shares(at.dt.hour, 24)),
            ("day_of_week", 0.10, baseline.weekdays, shares(at.dt.day_of_week, 7)),
            ("event_id_mix", 0.15, [baseline.event_ids.get(k, 0) for k in kinds], [ids.get(k, 0) for k in kinds]),
        ):
            index = _stability_index(before, now)
            score += min(index / PSI_WORST, 1.0) * weight
            if index > PSI_CHANGED:
                changed(driver, f"{driver} shifted (index {index:.2f})")

        # one share stays unused: the number of events per day is not compared
        weight = 0.40 / (len(baseline.numbers) + 1)
        for name, before in baseline.numbers.items():
            values = pd.to_numeric(recent[name], errors="coerce").dropna().to_numpy(float) if name in recent.columns else []
            if len(values) < 5 or len(before["sample"]) < 5:
                continue
            part = 0.0
            test = stats.ks_2samp(before["sample"], values)
            if test.pvalue < KS_SIGNIFICANT:
                part += test.statistic * 0.5
                changed(name, f"{name} is distributed differently (ks {test.statistic:.2f})")
            moved = (values.mean() - before["mean"]) / (max(before["std"], 1e-6) / np.sqrt(len(values)))
            if abs(moved) > AVERAGE_MOVED:
                part += min(abs(moved) / 10, 0.5)
                changed(name, f"{name} went {'up' if moved > 0 else 'down'} from {before['mean']:.2f} to {values.mean():.2f} on average")
            score += min(part, 1.0) * weight

        columns = ("NewProcessName", "ParentProcessName", "computer")
        for name in columns:
            if name not in recent.columns or name not in baseline.names:
                continue
            values = set(recent[name].dropna().astype(str))
            if not values:
                continue
            new = sorted(values - baseline.names[name].keys())
            share = len(new) / len(values)
            score += min(share / NEW_NAMES, 1.0) * 0.20 / len(columns)
            if share > NEW_NAMES:
                changed(name, f"{share:.0%} of {name} never seen before, such as {', '.join(new[:3])}")

        report.score = float(np.clip(score, 0.0, 1.0))
        report.level = next(level for floor, level in LEVELS if report.score >= floor)
        return report


def _stability_index(before, now) -> float:
    """how different two distributions over the same bins are. 0 when they are the same."""
    b, n = np.asarray(before, dtype=float) + 1e-8, np.asarray(now, dtype=float) + 1e-8
    b, n = b / b.sum(), n / n.sum()
    return float(np.sum((n - b) * np.log(n / b)))

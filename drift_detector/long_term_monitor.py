"""
long_term_monitor.py
--------------------
finds accounts that change slowly. every run compares the last days with the profiles and adds a row
per account to a ledger. four checks then read the ledger, for what no single day shows:

  TREND_SLOPE           the score keeps rising
  THRESHOLD_CROSSINGS   too many of the last ten runs were above "watch"
  EWMA_DEVIATION        a sudden step up after a long calm
  STREAK_DETECTOR       several runs in a row above "watch"

    python baseline_profiler.py --until 2026-12-01      the profiles, once
    python long_term_monitor.py                         compare the last day, from cron
    python long_term_monitor.py --reprocess-all         every stored day, one after the other
    python long_term_monitor.py --show-entity wardog    the history of one account
    python long_term_monitor.py --leaderboard           who changed the most
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline_profiler import BaselineProfiler
from drift_comparator import CHANGED, DriftComparator, DriftReport
from log_store import LogStore
from storage import write_json

# from which value on a check warns, and from which it alerts
SLOPE = (0.02, 0.05)        # rise of the score per run
CROSSINGS = (0.40, 0.65)    # share of the last ten runs
STEP = (2.0, 3.0)           # standard deviations
STREAK = (3, 5)             # runs in a row
MIN_RUNS = 4                # a trend needs a few points


class LongTermMonitor:
    def __init__(self, store_root: str = "./log_store", profile_dir: str = "./profiles",
                 ledger_path: str = "./drift_ledger.csv", alerts_path: str = "./long_term_alerts.json", recent_days: int = 1):
        self.store = LogStore(store_root)
        self.profiler = BaselineProfiler(profile_dir)
        self.ledger_path, self.alerts_path = Path(ledger_path), Path(alerts_path)
        self.recent_days = recent_days

    def evaluate(self, reference_date: str | None = None) -> list[dict]:
        """compares the days up to the given one, today when there is none, and returns the alerts."""
        if not self.profiler.profiles and not self.profiler.load():
            sys.exit(f"there are no profiles in {self.profiler.path.parent}. make them with baseline_profiler.py first")
        today = date.fromisoformat(reference_date) if reference_date else datetime.now(timezone.utc).date()
        recent = self.store.get_date_range(today - timedelta(days=self.recent_days), today)
        if recent.empty:
            print(f"nothing stored for {today}")
            return []
        print(f"{today}: {len(recent)} events")
        self._remember(DriftComparator(self.profiler).compare(recent))
        alerts = find_slow_drift(self.ledger())
        self._save_alerts(alerts, today)
        for a in sorted(alerts, key=lambda a: a["level"]):
            print(f"  {a['level']} {a['entity']}: {a['message']}")
        return alerts

    def ledger(self) -> pd.DataFrame:
        return pd.read_csv(self.ledger_path, keep_default_na=False) if self.ledger_path.exists() else pd.DataFrame()

    def _remember(self, reports: list[DriftReport]) -> None:
        if not reports:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = pd.DataFrame([{
            "entity_name": r.entity, "window_start": r.first_day, "window_end": r.last_day,
            "drift_score": round(r.score, 4), "drift_level": r.level, "event_count": r.events, "computed_at": now,
            **{f"top_driver_{n + 1}": (r.drivers + ["", "", ""])[n] for n in range(3)},
        } for r in reports])
        # the same days again replace what was known about them
        ledger = pd.concat([self.ledger(), rows], ignore_index=True)
        ledger.drop_duplicates(["entity_name", "window_start", "window_end"], keep="last").to_csv(self.ledger_path, index=False)

    def _save_alerts(self, alerts: list[dict], today: date) -> None:
        runs = json.loads(self.alerts_path.read_text(encoding="utf-8")) if self.alerts_path.exists() else []
        runs = [r for r in runs if r["run_date"] != str(today)]
        runs.append({"run_date": str(today), "run_at": datetime.now(timezone.utc).isoformat(), "alerts": alerts})
        write_json(self.alerts_path, runs)

    def show_entity(self, name: str, last: int = 20) -> None:
        ledger = self.ledger()
        rows = ledger[ledger["entity_name"].astype(str) == name].tail(last) if not ledger.empty else ledger
        if rows.empty:
            print(f"the ledger knows no {name}")
        for _, row in rows.iterrows():
            drivers = ", ".join(filter(None, (row["top_driver_1"], row["top_driver_2"], row["top_driver_3"])))
            print(f"{row['window_end']}  {row['drift_score']:.3f}  {row['drift_level'].lower():<9} {drivers}")

    def leaderboard(self, count: int = 10) -> None:
        ledger = self.ledger()
        if ledger.empty:
            print("the ledger is empty")
            return
        best = ledger.groupby("entity_name").agg(
            average=("drift_score", "mean"), highest=("drift_score", "max"), runs=("drift_score", "count"), latest=("window_end", "max"),
        ).sort_values("average", ascending=False).head(count)
        print(best.round(3).to_string())


def find_slow_drift(ledger: pd.DataFrame) -> list[dict]:
    alerts = []
    for entity, rows in ledger.groupby("entity_name") if not ledger.empty else []:
        rows = rows.sort_values("window_end")
        scores, levels = rows["drift_score"].to_numpy(float), rows["drift_level"].tolist()
        if len(scores) < 2:
            continue
        for algorithm, limits, check in (
            ("TREND_SLOPE", SLOPE, _slope(scores)),
            ("THRESHOLD_CROSSINGS", CROSSINGS, _crossings(levels)),
            ("EWMA_DEVIATION", STEP, _step(scores)),
            ("STREAK_DETECTOR", STREAK, _streak(levels)),
        ):
            value, message = check
            if value >= limits[0]:
                alerts.append({
                    "algorithm": algorithm, "level": "ALERT" if value >= limits[1] else "WARN", "entity": str(entity),
                    "message": message, "value": round(float(value), 4), "score": round(float(scores[-1]), 4),
                    "last_day": str(rows["window_end"].iloc[-1]),
                })
    return alerts


def _slope(scores: np.ndarray) -> tuple[float, str]:
    if len(scores) < MIN_RUNS:
        return 0.0, ""
    slope = float(np.polyfit(np.arange(len(scores)), scores, 1)[0])
    return slope, f"the score rises by {slope:.3f} per run, over {len(scores)} runs"


def _crossings(levels: list[str]) -> tuple[float, str]:
    recent = levels[-10:]
    above = sum(level in CHANGED for level in recent)
    return above / len(recent), f"{above} of the last {len(recent)} runs were above watch"


def _step(scores: np.ndarray) -> tuple[float, str]:
    if len(scores) < MIN_RUNS:
        return 0.0, ""
    smooth = [scores[0]]
    for score in scores[1:]:
        smooth.append(0.3 * score + 0.7 * smooth[-1])
    calm = np.array(smooth[:max(len(smooth) // 2, 2)])
    # a history that never moved must not turn a rise of 0.001 into many deviations
    deviation = float((smooth[-1] - calm.mean()) / max(calm.std(), 0.02))
    return deviation, f"the smoothed score is {deviation:.1f} deviations above the calm before, {smooth[-1]:.3f} instead of {calm.mean():.3f}"


def _streak(levels: list[str]) -> tuple[int, str]:
    streak = next((n for n, level in enumerate(reversed(levels)) if level not in CHANGED), len(levels))
    return streak, f"{streak} runs in a row above watch, now {levels[-1].lower()}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="find accounts that change slowly", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--store-root", default="./log_store")
    p.add_argument("--profile-dir", default="./profiles")
    p.add_argument("--ledger-path", default="./drift_ledger.csv")
    p.add_argument("--alerts-path", default="./long_term_alerts.json")
    p.add_argument("--recent-days", type=int, default=1, help="how many days before the last one to compare with it")
    p.add_argument("--reference-date", metavar="YYYY-MM-DD", help="take this day as today")
    p.add_argument("--reprocess-all", action="store_true", help="go through every stored day")
    p.add_argument("--show-entity", metavar="NAME", help="print the history of one account")
    p.add_argument("--leaderboard", action="store_true", help="print who changed the most")
    args = p.parse_args()

    monitor = LongTermMonitor(args.store_root, args.profile_dir, args.ledger_path, args.alerts_path, args.recent_days)
    if args.show_entity:
        monitor.show_entity(args.show_entity)
    elif args.leaderboard:
        monitor.leaderboard()
    else:
        for day in monitor.store.available_dates() if args.reprocess_all else [args.reference_date]:
            monitor.evaluate(day)

"""
batch_runner.py
---------------
scores windows logs against the days before them. meant for cron.

    python batch_runner.py --ingest logs/today.json                       store, learn, score today
    python batch_runner.py --ingest "/var/log/audit/*.json" --baseline-days 14
    python batch_runner.py --score-only logs/other.json                   score a file without storing it
    python batch_runner.py --score-only logs/other.json --use-saved-models
    python batch_runner.py --store-stats                                  what is stored so far
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from log_store import LogStore
from parse_logs import parse_log
from pipeline import DriftDetectionPipeline, models_exist, print_worst


class BatchRunner:
    def __init__(self, store_root: str = "./log_store", models_dir: str = "./models", output_dir: str = "./scored_output",
                 baseline_days: int = 7, threshold: float = 0.65, contamination: float = 0.02):
        self.store = LogStore(store_root)
        self.models_dir, self.output_dir, self.baseline_days = models_dir, output_dir, baseline_days
        self.pipeline = DriftDetectionPipeline(threshold=threshold, contamination=contamination)

    def run(self, ingest: list[str] | None = None, use_saved_models: bool = False,
            score_only: str | None = None) -> pd.DataFrame:
        for path in (p for pattern in ingest or [] for p in _files(pattern)):
            print(f"storing {path}")
            self.store.ingest(path)

        live = parse_log(score_only) if score_only else self.store.get_today()
        if live.empty:
            print("no events to score")
            return live

        if use_saved_models:
            if not models_exist(self.models_dir):
                sys.exit(f"there are no saved models in {self.models_dir}. run once without --use-saved-models")
            self.pipeline.load_models(self.models_dir)
            result = self.pipeline.score(live)
        elif not (baseline := self.store.get_baseline(self.baseline_days)).empty:
            self.pipeline.fit(baseline)
            self.pipeline.save_models(self.models_dir)
            result = self.pipeline.score(live)
        else:
            print(f"nothing stored from the last {self.baseline_days} days, so the events are only compared with each other")
            result = self.pipeline.run(live)

        os.makedirs(self.output_dir, exist_ok=True)
        out = os.path.join(self.output_dir, f"scored_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv")
        result.to_csv(out, index=False)
        print(f"scored events: {out}")
        print_worst(result, 10)
        return result


def _files(pattern: str) -> list[str]:
    found = sorted(glob.glob(pattern))
    if not found:
        sys.exit(f"no file matches {pattern}")
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="score windows logs against the days before them",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ingest", nargs="+", metavar="PATH", help="log files to store first, patterns are fine")
    p.add_argument("--score-only", metavar="PATH", help="score this file without storing it")
    p.add_argument("--use-saved-models", action="store_true", help="use what the last run learned instead of learning again")
    p.add_argument("--store-root", default="./log_store")
    p.add_argument("--models-dir", default="./models")
    p.add_argument("--output-dir", default="./scored_output")
    p.add_argument("--baseline-days", type=int, default=7, help="how many days before today count as normal")
    p.add_argument("--threshold", type=float, default=0.65, help="flag events from this score on")
    p.add_argument("--contamination", type=float, default=0.02, help="expected share of anomalies")
    p.add_argument("--store-stats", action="store_true", help="show what is stored and stop")
    args = p.parse_args()

    if args.store_stats:
        stats = LogStore(args.store_root).stats()
        print("nothing stored yet" if stats.empty else stats.to_string(index=False))
    else:
        BatchRunner(args.store_root, args.models_dir, args.output_dir, args.baseline_days, args.threshold,
                    args.contamination).run(args.ingest, args.use_saved_models, args.score_only)

"""
pipeline.py
-----------
the offline drift model for windows audit logs: four detectors, each looking at one kind of change,
and one score per event. ARCHITECTURE.md explains the design.

    python pipeline.py audit.json
    python pipeline.py audit.json --strategy max --threshold 0.70 --out results.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detectors.lateral import LateralMovementDetector
from detectors.process import ProcessDetector
from detectors.temporal import TemporalDetector
from detectors.ueba import UEBADetector
from features import build_all_features, in_order
from fusion import STRATEGIES, ScoreFusion
from parse_logs import parse_log

# which set of features each detector looks at
FEATURES = {"ueba": "user", "process": "process", "lateral": "graph", "temporal": "temporal"}


class DriftDetectionPipeline:
    """
    weights       : how much each detector counts, see `DEFAULT_WEIGHTS`
    strategy      : how the four scores become one, see fusion.py
    threshold     : events from this score on are flagged
    contamination : expected share of anomalies in normal traffic
    """

    def __init__(self, weights: dict[str, float] | None = None, strategy: str = "weighted_mean",
                 threshold: float = 0.65, contamination: float = 0.02):
        self.detectors = {
            "ueba": UEBADetector(contamination),
            "process": ProcessDetector(contamination),
            "lateral": LateralMovementDetector(contamination),
            "temporal": TemporalDetector(),
        }
        self.fusion = ScoreFusion(weights, strategy, threshold)

    def fit(self, events: pd.DataFrame) -> None:
        """learn what is normal from events that are assumed to be."""
        self._fit(build_all_features(in_order(events)))

    def score(self, events: pd.DataFrame) -> pd.DataFrame:
        """the events in order of time, with the score of each detector and the combined one."""
        events = in_order(events)
        return self._score(events, build_all_features(events))

    def run(self, source: str | pd.DataFrame) -> pd.DataFrame:
        """learn from a log and score the same log, to look back at a single capture."""
        events = in_order(parse_log(source) if isinstance(source, str) else source)
        features = build_all_features(events)
        self._fit(features)
        return self._score(events, features)

    def run_incremental(self, baseline: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
        """learn from a period you trust, score newer events."""
        self.fit(baseline)
        return self.score(live)

    def _fit(self, features: dict[str, pd.DataFrame]) -> None:
        for name, detector in self.detectors.items():
            detector.fit(features[FEATURES[name]])

    def _score(self, events: pd.DataFrame, features: dict[str, pd.DataFrame]) -> pd.DataFrame:
        scores = {name: detector.score(features[FEATURES[name]]) for name, detector in self.detectors.items()}
        result = self.fusion.build_result_df(events, scores)
        self.fusion.summary(result)
        return result

    def save_models(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        for name, detector in self.detectors.items():
            detector.save(os.path.join(directory, f"{name}.json"))

    def load_models(self, directory: str) -> None:
        for name, detector in self.detectors.items():
            detector.load(os.path.join(directory, f"{name}.json"))


def models_exist(directory: str) -> bool:
    return all(os.path.exists(os.path.join(directory, f"{name}.json")) for name in FEATURES)


def print_worst(result: pd.DataFrame, count: int) -> None:
    worst = result[result["is_anomaly"]].sort_values("anomaly_score", ascending=False).head(count)
    if worst.empty:
        print("no event reached the threshold.")
        return
    columns = ["timestamp", "event_id", "computer", "SubjectUserName", "NewProcessName", "CommandLine",
               "anomaly_score", "severity", *(f"score_{name}" for name in FEATURES)]
    print(f"\nthe {len(worst)} most unusual events:\n")
    print(worst[[c for c in columns if c in worst.columns]].to_string(index=False, max_colwidth=60))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="score a windows audit log for unusual events",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="an .evtx or .json audit log")
    p.add_argument("--strategy", default="weighted_mean", choices=STRATEGIES, help="how the four scores become one")
    p.add_argument("--threshold", type=float, default=0.65, help="flag events from this score on")
    p.add_argument("--contamination", type=float, default=0.02, help="expected share of anomalies")
    p.add_argument("--out", help="where the scored events go, next to the input by default")
    p.add_argument("--top", type=int, default=20, help="how many of the worst events to print")
    args = p.parse_args()

    scored = DriftDetectionPipeline(None, args.strategy, args.threshold, args.contamination).run(args.input)
    out = args.out or os.path.splitext(args.input)[0] + "_scored.csv"
    scored.to_csv(out, index=False)
    print(f"scored events: {out}")
    print_worst(scored, args.top)

"""
pipeline.py
-----------
end-to-end behavioral drift detection pipeline.

usage
-----
  # from python
  from pipeline import `DriftDetectionPipeline`
  pipeline = `DriftDetectionPipeline()`
  result   = pipeline.run("path/to/audit.json")
  result.to_csv("scored_events.csv", index=false)

  # from cli
  python pipeline.py audit.json
  python pipeline.py audit.json --strategy max --threshold 0.70 --out results.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# local imports - add project root to path when running as __main__
sys.path.insert(0, os.path.dirname(__file__))

from features import build_all_features
from detectors.ueba     import UEBADetector
from detectors.process  import ProcessDetector
from detectors.lateral  import LateralMovementDetector
from detectors.temporal import TemporalDetector
from fusion             import ScoreFusion, DEFAULT_WEIGHTS, FusionStrategy


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

class DriftDetectionPipeline:
    """
    orchestrates feature engineering, detector training, scoring, and fusion.

    architecture overview
    ---------------------

      raw log `DataFrame`  (from parse_logs.py)
              │
              ▼
      ┌─────────────────────────┐
      │   feature engineering   │
      │  user / process /       │
      │  graph / temporal       │
      └────────┬────────────────┘
               │
       ┌───────┼──────────────────────┐
       ▼       ▼          ▼           ▼
    ueba    process    lateral    temporal
    (if)   (tfidf+if)   (if)      (gmm)
       │       │          │           │
       └───────┴──────────┴───────────┘
                          │
                    ┌─────▼─────┐
                    │  fusion   │  weighted_mean / max /
                    │  layer    │  softmax_weighted /
                    └─────┬─────┘  geometric_mean
                          │
                  per-event anomaly score  [0-1]
                  + severity label
                  + is_anomaly flag

    parameters
    ----------
    weights    : dict  optional  - override `DEFAULT_WEIGHTS`
    strategy   : str             - fusion strategy
    threshold  : float           - anomaly flag cutoff
    contamination : float        - passed to all if-based detectors
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        strategy: FusionStrategy          = "weighted_mean",
        threshold: float                  = 0.65,
        contamination: float              = 0.02,
    ):
        self.contamination = contamination

        self.detectors = {
            "ueba":     UEBADetector(contamination=contamination),
            "process":  ProcessDetector(contamination=contamination),
            "lateral":  LateralMovementDetector(contamination=contamination),
            "temporal": TemporalDetector(contamination=contamination),
        }

        self.fusion = ScoreFusion(
            weights=weights,
            strategy=strategy,
            threshold=threshold,
        )

    # ------------------------------------------------------------------
    # main entry points
    # ------------------------------------------------------------------

    def run(self, source: str | pd.DataFrame) -> pd.DataFrame:
        """
        load logs, engineer features, fit all detectors, score, and fuse.

        parameters
        ----------
        source : str path to a .json / .evtx file, or an already-parsed `DataFrame`

        returns
        -------
        result_df : original events + score columns appended
        """
        # 1. load
        df = self._load(source)
        print(f"\n[Pipeline] {len(df)} events loaded")

        # 2. feature engineering
        print("[Pipeline] Engineering features ...")
        feature_sets = build_all_features(df)

        # 3. fit + score each detector
        print("[Pipeline] Fitting detectors ...")
        sub_scores: dict[str, np.ndarray] = {}

        detector_to_features = {
            "ueba":     feature_sets["user"],
            "process":  feature_sets["process"],
            "lateral":  feature_sets["graph"],
            "temporal": feature_sets["temporal"],
        }

        for name, detector in self.detectors.items():
            feats = detector_to_features[name]
            # transductive mode: fit and score the same window
            # in production, swap to: detector.fit(baseline_feats).score(live_feats)
            scores = detector.fit_score(feats)
            sub_scores[name] = scores
            print(f"  [{name}] scored {len(scores)} events  "
                  f"(mean={scores.mean():.3f}, max={scores.max():.3f})")

        # 4. fuse
        print("[Pipeline] Fusing scores ...")
        fused = self.fusion.fuse(sub_scores)

        # 5. assemble result
        result = self.fusion.build_result_df(df, sub_scores, fused)
        self.fusion.summary(result)

        return result

    def run_incremental(
        self,
        baseline_df: pd.DataFrame,
        live_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        production mode: fit on a historical baseline, score only new events.

        parameters
        ----------
        baseline_df : historical events (assumed normal)
        live_df     : new events to score

        returns
        -------
        scored live_df with anomaly columns appended.
        """
        print(f"\n[Pipeline] Fitting on {len(baseline_df)} baseline events ...")
        base_features = build_all_features(baseline_df)

        detector_to_base = {
            "ueba":     base_features["user"],
            "process":  base_features["process"],
            "lateral":  base_features["graph"],
            "temporal": base_features["temporal"],
        }

        for name, detector in self.detectors.items():
            detector.fit(detector_to_base[name])

        print(f"[Pipeline] Scoring {len(live_df)} live events ...")
        live_features = build_all_features(live_df)

        detector_to_live = {
            "ueba":     live_features["user"],
            "process":  live_features["process"],
            "lateral":  live_features["graph"],
            "temporal": live_features["temporal"],
        }

        sub_scores = {}
        for name, detector in self.detectors.items():
            sub_scores[name] = detector.score(detector_to_live[name])

        fused  = self.fusion.fuse(sub_scores)
        result = self.fusion.build_result_df(live_df, sub_scores, fused)
        self.fusion.summary(result)
        return result

    def save_models(self, directory: str) -> None:
        """persist all fitted detectors to disk."""
        os.makedirs(directory, exist_ok=True)
        for name, detector in self.detectors.items():
            detector.save(os.path.join(directory, f"{name}.pkl"))

    def load_models(self, directory: str) -> None:
        """reload all detectors from a saved directory."""
        from detectors.base import BaseDetector
        for name in self.detectors:
            path = os.path.join(directory, f"{name}.pkl")
            if os.path.exists(path):
                self.detectors[name] = BaseDetector.load(path)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load(source) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            return source.copy()
        # import here to avoid circular dependency if used as a library
        from parse_logs import parse_log
        return parse_log(source)


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Behavioral drift detection pipeline for Windows audit logs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input",          help="Path to .json or .evtx audit log")
    p.add_argument("--strategy",     default="weighted_mean",
                   choices=["weighted_mean", "max", "softmax_weighted", "geometric_mean"],
                   help="Score fusion strategy")
    p.add_argument("--threshold",    type=float, default=0.65,
                   help="Anomaly flag threshold (0-1)")
    p.add_argument("--contamination",type=float, default=0.02,
                   help="Expected anomaly fraction for Isolation Forest")
    p.add_argument("--out",          default=None,
                   help="Output CSV path (default: <input>_scored.csv)")
    p.add_argument("--top",          type=int, default=20,
                   help="Print top-N anomalous events to stdout")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    pipeline = DriftDetectionPipeline(
        strategy=args.strategy,
        threshold=args.threshold,
        contamination=args.contamination,
    )

    result = pipeline.run(args.input)

    out_path = args.out or os.path.splitext(args.input)[0] + "_scored.csv"
    result.to_csv(out_path, index=False)
    print(f"[Pipeline] Results saved → {out_path}")

    # print top anomalies
    top = (
        result[result["is_anomaly"]]
        .sort_values("anomaly_score", ascending=False)
        .head(args.top)
    )
    display_cols = [
        c for c in ["timestamp", "event_id", "computer", "SubjectUserName",
                    "NewProcessName", "CommandLine",
                    "anomaly_score", "severity",
                    "score_ueba", "score_process", "score_lateral", "score_temporal"]
        if c in result.columns
    ]
    if not top.empty:
        print(f"\n[Pipeline] Top {len(top)} anomalous events:\n")
        print(top[display_cols].to_string(index=False))
    else:
        print("[Pipeline] No events exceeded the anomaly threshold.")

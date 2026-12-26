"""
fusion.py
---------
one score per event out of the four detectors' scores.

  weighted_mean      each detector counts by its weight. the default
  max                the loudest detector decides. misses the least, flags the most
  softmax_weighted   like weighted_mean, but the weights only say which matters more
  geometric_mean     high only when several detectors agree
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STRATEGIES = ["weighted_mean", "max", "softmax_weighted", "geometric_mean"]

# command lines are the most specific evidence there is, odd hours on their own the least
DEFAULT_WEIGHTS = {"ueba": 0.25, "process": 0.35, "lateral": 0.25, "temporal": 0.15}


class ScoreFusion:
    def __init__(self, weights: dict[str, float] | None = None, strategy: str = "weighted_mean", threshold: float = 0.65):
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}, it can be {', '.join(STRATEGIES)}")
        self.weights = weights or DEFAULT_WEIGHTS
        self.strategy = strategy
        self.threshold = threshold

    def fuse(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        weights = np.array([self.weights.get(name, 1.0) for name in scores], dtype=float)
        matrix = np.column_stack(list(scores.values()))
        if self.strategy == "max":
            fused = matrix.max(axis=1)
        elif self.strategy == "geometric_mean":
            # a single zero must not wipe out the other three
            fused = np.exp(np.log(matrix + 1e-6).mean(axis=1))
        else:
            if self.strategy == "softmax_weighted":
                weights = np.exp(weights - weights.max())
            fused = matrix @ (weights / weights.sum())
        return np.clip(fused, 0.0, 1.0)

    def build_result_df(self, events: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
        """the events with a column per detector, the combined score, a severity and a flag."""
        fused = self.fuse(scores)
        out = events.copy()
        for name, values in scores.items():
            out[f"score_{name}"] = values
        out["anomaly_score"] = fused
        out["is_anomaly"] = fused >= self.threshold
        out["severity"] = pd.cut(fused, bins=[0.0, 0.40, 0.65, 0.85, 1.01],
                                 labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"], right=False)
        return out

    def summary(self, result: pd.DataFrame) -> None:
        counts = result["severity"].value_counts()
        print(f"{len(result)} events scored, {int(result['is_anomaly'].sum())} flagged from {self.threshold} on. " +
              ", ".join(f"{counts[s]} {s.lower()}" for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")))

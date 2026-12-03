"""
detectors/lateral.py
--------------------
lateral movement detector using graph-derived edge features.

model  : isolation forest on per-event graph statistics.
why    : lateral movement leaves a graph signature - an attacker touches
         many hosts in short time windows, creates new source→target edges,
         and elevates privilege.  these patterns are hard to fake as normal.

drift signals targeted
----------------------
  - a user suddenly reaches an abnormally high number of distinct hosts (fan-out)
  - many new (never-before-seen) src→dst edges appearing
  - high in-degree on a single destination (many sources piling into one target)
  - privilege use coinciding with novel edge creation
  - multi-hop chains (attacker pivoting a → b → c)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .base import BaseDetector


class LateralMovementDetector(BaseDetector):
    """
    isolation forest over graph-topology features extracted per event.

    parameters
    ----------
    contamination : float
        expected anomaly fraction.
    n_estimators  : int
        isolation forest tree count.
    high_fanout_threshold : int
        number of unique destinations above which an event is pre-flagged.
        used only for the `explain()` helper, not for scoring.
    """

    FEATURE_COLS = [
        "src_out_degree_1h",
        "dst_in_degree_1h",
        "edge_frequency_1h",
        "is_new_edge",
        "is_privileged_logon",
        "hop_count",
    ]

    def __init__(
        self,
        contamination: float      = 0.02,
        n_estimators: int         = 200,
        high_fanout_threshold: int = 5,
        random_state: int          = 42,
    ):
        super().__init__("LateralMovement-IsolationForest")
        self.contamination        = contamination
        self.high_fanout_threshold = high_fanout_threshold
        self._scaler = StandardScaler()
        self._model  = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

    def _extract(self, features: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.FEATURE_COLS if c in features.columns]
        return features[cols].fillna(0).values.astype(float)

    def fit(self, features: pd.DataFrame) -> "LateralMovementDetector":
        X = self._extract(features)
        X = self._scaler.fit_transform(X)
        self._model.fit(X)
        self._fitted = True
        print(f"  [{self.name}] fitted on {len(X)} events")
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before score()")
        X   = self._extract(features)
        X   = self._scaler.transform(X)
        raw = -self._model.decision_function(X)
        return self._normalise_scores(raw)

    def explain(self, features: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
        """
        return a human-readable explanation for the top anomalous events.

        parameters
        ----------
        features : `pd.DataFrame`  (graph feature set)
        scores   : np.ndarray    (output of score())

        returns
        -------
        `DataFrame` with event index, score, and a short reason string.
        """
        reasons = []
        for i, row in features.iterrows():
            parts = []
            if row.get("src_out_degree_1h", 0) >= self.high_fanout_threshold:
                parts.append(f"high fan-out ({int(row['src_out_degree_1h'])} hosts/1h)")
            if row.get("is_new_edge", 0):
                parts.append("new src→dst edge")
            if row.get("is_privileged_logon", 0):
                parts.append("privileged logon")
            if row.get("hop_count", 0) > 1:
                parts.append(f"multi-hop ({int(row['hop_count'])} hops)")
            if row.get("dst_in_degree_1h", 0) >= self.high_fanout_threshold:
                parts.append(f"high fan-in on target ({int(row['dst_in_degree_1h'])} sources)")
            reasons.append("; ".join(parts) if parts else "-")

        return pd.DataFrame({
            "event_index":       list(features.index),
            "lateral_score":     scores,
            "lateral_reason":    reasons,
        })

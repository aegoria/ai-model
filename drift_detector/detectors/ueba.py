"""
detectors/ueba.py
-----------------
User and Entity Behavior Analytics (UEBA) detector.

Model : Isolation Forest
Why   : Works well on tabular user-stat vectors; no labels needed;
        naturally handles mixed-scale numeric features; fast at inference.

Drift signals targeted
----------------------
  - Abnormal logon frequency for a user
  - Sudden spike in failed authentication
  - User accessing an unusual number of hosts
  - Privilege escalation bursts
  - Sharp change in process diversity
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .base import BaseDetector


class UEBADetector(BaseDetector):
    """
    Isolation Forest trained on per-event user-behaviour statistics.

    Parameters
    ----------
    contamination : float
        Expected fraction of anomalous events in training data.
        Tune upward (e.g. 0.05–0.10) for noisier environments.
    n_estimators : int
        Number of isolation trees.  200 is a good default.
    random_state : int
        Seed for reproducibility.
    """

    FEATURE_COLS = [
        "user_logon_rate_1h",
        "user_failed_logon_1h",
        "user_unique_hosts_1h",
        "user_priv_use_1h",
        "user_process_diversity",
        "user_encoded",
    ]

    def __init__(
        self,
        contamination: float = 0.02,
        n_estimators: int    = 200,
        random_state: int    = 42,
    ):
        super().__init__("UEBA-IsolationForest")
        self.contamination = contamination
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

    def fit(self, features: pd.DataFrame) -> "UEBADetector":
        X = self._extract(features)
        X = self._scaler.fit_transform(X)
        self._model.fit(X)
        self._fitted = True
        print(f"  [{self.name}] fitted on {len(X)} events")
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before score()")
        X = self._extract(features)
        X = self._scaler.transform(X)
        # decision_function returns higher = more normal; negate then normalise
        raw = -self._model.decision_function(X)
        return self._normalise_scores(raw)

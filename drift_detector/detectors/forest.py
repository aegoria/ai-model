"""an isolation forest on scaled numbers, which is all that two of the detectors are."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .base import BaseDetector


class ForestDetector(BaseDetector):
    def __init__(self, contamination: float = 0.02, n_estimators: int = 200, random_state: int = 42):
        super().__init__()
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=n_estimators, contamination=contamination, random_state=random_state, n_jobs=-1
        )

    def _fit(self, features: pd.DataFrame) -> None:
        self._model.fit(self._scaler.fit_transform(self._numbers(features)))

    def _strangeness(self, features: pd.DataFrame) -> np.ndarray:
        return -self._model.decision_function(self._scaler.transform(self._numbers(features)))

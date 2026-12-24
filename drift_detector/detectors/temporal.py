"""
activity at unusual times. normal days have several peaks, morning, afternoon, a nightly job, and a
gaussian mixture can learn each of them. too few events for that are measured by their distance
from the average instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .base import BaseDetector

MIN_EVENTS_FOR_MIXTURE = 50


class TemporalDetector(BaseDetector):
    name = "time of day"
    COLUMNS = [
        "hour_sin", "hour_cos", "day_of_week", "is_off_hours", "is_weekend",
        "seconds_since_prev", "events_last_5min", "user_events_last_5min",
    ]

    def __init__(self, n_components: int = 4, random_state: int = 42):
        super().__init__()
        self._components, self._random_state = n_components, random_state
        self._scaler = StandardScaler()
        self._mixture: GaussianMixture | None = None
        self._mean = self._spread = None

    def _fit(self, features: pd.DataFrame) -> None:
        scaled = self._scaler.fit_transform(self._numbers(features))
        if len(scaled) < MIN_EVENTS_FOR_MIXTURE:
            self._mixture = None
            self._mean, self._spread = scaled.mean(axis=0), scaled.std(axis=0) + 1e-8
        else:
            self._mixture = GaussianMixture(self._components, max_iter=200, random_state=self._random_state).fit(scaled)

    def _strangeness(self, features: pd.DataFrame) -> np.ndarray:
        scaled = self._scaler.transform(self._numbers(features))
        if self._mixture is None:
            return np.sqrt((((scaled - self._mean) / self._spread) ** 2).mean(axis=1))
        return -self._mixture.score_samples(scaled)

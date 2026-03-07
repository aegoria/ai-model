"""
detectors/temporal.py
---------------------
Temporal / time-of-day behavioral drift detector.

Model  : Gaussian Mixture Model (GMM) on temporal features.
Why    : Normal user activity clusters around predictable time windows
         (work hours on weekdays).  A GMM learns these multi-modal clusters.
         Events outside all clusters get a low likelihood → high anomaly score.

         Falls back to a statistical z-score approach when sample count is
         too small to fit a GMM reliably (< 50 events).

Drift signals targeted
----------------------
  - Activity at unusual hours (2 AM logins for a 9-to-5 user)
  - Weekend activity from accounts that never work weekends
  - Sudden burst inter-event patterns (automated tooling rhythm)
  - Compressed inter-event timing suggesting scripted execution
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .base import BaseDetector


# Minimum events needed to attempt GMM fitting
_GMM_MIN_SAMPLES = 50


class TemporalDetector(BaseDetector):
    """
    GMM-based temporal drift detector.

    Parameters
    ----------
    n_components : int
        Number of Gaussian mixture components.  3–5 works for most orgs
        (early-morning, core hours, evening, off-hours, weekend).
    contamination : float
        Used only for the z-score fallback path.
    covariance_type : str
        GMM covariance structure.  'full' is most expressive.
    random_state : int
    """

    FEATURE_COLS = [
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_off_hours",
        "is_weekend",
        "seconds_since_prev",
        "events_last_5min",
        "user_events_last_5min",
    ]

    def __init__(
        self,
        n_components: int    = 4,
        contamination: float = 0.02,
        covariance_type: str = "full",
        random_state: int    = 42,
    ):
        super().__init__("Temporal-GMM")
        self.n_components    = n_components
        self.contamination   = contamination
        self._scaler         = StandardScaler()
        self._gmm            = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=random_state,
            max_iter=200,
        )
        self._use_fallback   = False
        self._fallback_mean  = None
        self._fallback_std   = None

    def _extract(self, features: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.FEATURE_COLS if c in features.columns]
        return features[cols].fillna(0).values.astype(float)

    def fit(self, features: pd.DataFrame) -> "TemporalDetector":
        X = self._extract(features)

        if len(X) < _GMM_MIN_SAMPLES:
            # Fall back to z-score on the raw feature matrix
            print(f"  [{self.name}] small sample ({len(X)}); using z-score fallback")
            self._use_fallback  = True
            X_scaled            = self._scaler.fit_transform(X)
            self._fallback_mean = X_scaled.mean(axis=0)
            self._fallback_std  = X_scaled.std(axis=0) + 1e-8
        else:
            X_scaled = self._scaler.fit_transform(X)
            self._gmm.fit(X_scaled)
            self._use_fallback = False
            print(f"  [{self.name}] fitted GMM ({self.n_components} components) "
                  f"on {len(X)} events")

        self._fitted = True
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before score()")

        X        = self._extract(features)
        X_scaled = self._scaler.transform(X)

        if self._use_fallback:
            # Mahalanobis-ish z-score: mean squared z over all features
            z   = (X_scaled - self._fallback_mean) / self._fallback_std
            raw = np.sqrt((z ** 2).mean(axis=1))
        else:
            # Negative log-likelihood: higher = less likely = more anomalous
            raw = -self._gmm.score_samples(X_scaled)

        return self._normalise_scores(raw)

    def time_profile(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a summary of the temporal distribution for diagnostics.
        Shows average event counts per hour-of-day bucket.
        """
        if "hour_of_day" not in features.columns:
            return pd.DataFrame()
        return (
            features.groupby("hour_of_day")
            .size()
            .rename("event_count")
            .reset_index()
        )

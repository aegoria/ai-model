"""
detectors/base.py
-----------------
Abstract base class all sub-detectors inherit from.
Each detector:
  - trains an unsupervised model on a baseline window
  - scores new events, returning a 0–1 anomaly score
  - can be serialised / deserialised with pickle
"""

import abc
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


class BaseDetector(abc.ABC):
    """
    Interface contract for every behavioral drift sub-detector.

    Subclasses must implement:
        fit(features: pd.DataFrame) -> self
        score(features: pd.DataFrame) -> np.ndarray   (values in [0, 1])
    """

    def __init__(self, name: str):
        self.name    = name
        self._fitted = False

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def fit(self, features: pd.DataFrame) -> "BaseDetector":
        """Train on a baseline (assumed-normal) feature DataFrame."""

    @abc.abstractmethod
    def score(self, features: pd.DataFrame) -> np.ndarray:
        """
        Return a float array of shape (len(features),) with values in [0, 1].
        0 = perfectly normal,  1 = maximally anomalous.
        """

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def fit_score(self, features: pd.DataFrame) -> np.ndarray:
        """Fit and immediately score the same data (for baseline analysis)."""
        self.fit(features)
        return self.score(features)

    @staticmethod
    def _normalise_scores(raw: np.ndarray) -> np.ndarray:
        """
        Min-max normalise raw scores to [0, 1].
        Handles edge case where all scores are identical.
        """
        lo, hi = raw.min(), raw.max()
        if hi == lo:
            return np.zeros_like(raw, dtype=float)
        return (raw - lo) / (hi - lo)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"  Saved {self.name} → {path}")

    @classmethod
    def load(cls, path: str) -> "BaseDetector":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"  Loaded {obj.name} from {path}")
        return obj

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return f"<{self.__class__.__name__} name={self.name!r} {status}>"

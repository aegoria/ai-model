"""what the four detectors share: fitting on normal events, scoring new ones, saving and loading."""

from __future__ import annotations

import abc

import numpy as np
import pandas as pd

from storage import read_json, write_json


class BaseDetector(abc.ABC):
    name: str
    COLUMNS: list[str]      # the features it looks at

    def __init__(self):
        self._rows: pd.DataFrame | None = None      # what it was fitted on

    @abc.abstractmethod
    def _fit(self, features: pd.DataFrame) -> None: ...

    @abc.abstractmethod
    def _strangeness(self, features: pd.DataFrame) -> np.ndarray:
        """a number per event, on any scale. higher is stranger."""

    def fit(self, features: pd.DataFrame) -> "BaseDetector":
        self._rows = features[[c for c in self.COLUMNS if c in features.columns]].reset_index(drop=True)
        self._fit(self._rows)
        print(f"  {self.name}: fitted on {len(self._rows)} events")
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """0 to 1, relative to the events scored together: the strangest of them always gets a 1."""
        if self._rows is None:
            raise RuntimeError("call fit() before score()")
        raw = self._strangeness(features)
        low, high = raw.min(), raw.max()
        return np.zeros(len(raw)) if high == low else (raw - low) / (high - low)

    def _numbers(self, features: pd.DataFrame) -> np.ndarray:
        columns = [c for c in self.COLUMNS if c in features.columns and c != "CommandLine"]
        return features[columns].fillna(0).values.astype(float)

    def save(self, path: str) -> None:
        """the rows it was fitted on. fitting on them again gives the same detector."""
        write_json(path, {"columns": list(self._rows.columns), "rows": self._rows.values.tolist()})

    def load(self, path: str) -> None:
        saved = read_json(path)
        self.fit(pd.DataFrame(saved["rows"], columns=saved["columns"]))

"""
command lines that look different. they are cut into pieces of 2 to 4 characters, so an encoded payload
or a new tool stands out whatever it is called, and a few plain numbers are added.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from .forest import ForestDetector

MIN_COMMANDS = 5    # with fewer command lines than this there is no vocabulary to learn


class ProcessDetector(ForestDetector):
    name = "processes"
    COLUMNS = [
        "cmdline_length", "cmdline_entropy", "suspicious_token_count", "has_encoded_payload",
        "process_depth", "is_process_event", "parent_is_office", "proc_name_encoded", "CommandLine",
    ]

    def __init__(self, contamination: float = 0.02, n_estimators: int = 200, random_state: int = 42):
        super().__init__(contamination, n_estimators, random_state)
        self._words = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=2000, sublinear_tf=True)
        self._has_words = False

    @staticmethod
    def _commands(features: pd.DataFrame) -> list[str]:
        if "CommandLine" not in features.columns:
            return [""] * len(features)
        return features["CommandLine"].fillna("").astype(str).tolist()

    def _fit(self, features: pd.DataFrame) -> None:
        commands = self._commands(features)
        numbers = self._scaler.fit_transform(self._numbers(features))
        self._has_words = sum(1 for c in commands if c.strip()) >= MIN_COMMANDS
        if self._has_words:
            numbers = hstack([self._words.fit_transform(commands), csr_matrix(numbers)])
        self._model.fit(numbers)

    def _strangeness(self, features: pd.DataFrame) -> np.ndarray:
        numbers = self._scaler.transform(self._numbers(features))
        if self._has_words:
            numbers = hstack([self._words.transform(self._commands(features)), csr_matrix(numbers)])
        return -self._model.decision_function(numbers)

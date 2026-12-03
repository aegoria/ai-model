"""
detectors/process.py
--------------------
process creation and command-line anomaly detector.

model  : tf-idf (character n-gram) → isolation forest
why    : treats command-line strings as documents; character n-grams capture
         obfuscated/encoded payloads and novel lolbin patterns without needing
         labelled data.  combined with hand-crafted numeric features for
         fast low-fp detection of known-bad patterns.

drift signals targeted
----------------------
  - novel command-line structures never seen in baseline
  - encoded payloads (-enc, base64 blobs)
  - suspicious parent→child process chains (e.g. office → powershell)
  - unusual process path depth or entropy
  - lolbin abuse (certutil, mshta, regsvr32, …)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

from .base import BaseDetector


class ProcessDetector(BaseDetector):
    """
    hybrid tf-idf + numeric feature isolation forest for command-line drift.

    parameters
    ----------
    contamination : float
        expected anomaly fraction.
    ngram_range   : tuple
        character n-gram range for tf-idf.  (2,4) captures subword patterns.
    max_features  : int
        vocabulary size cap for tf-idf.
    n_estimators  : int
        isolation forest tree count.
    """

    NUMERIC_COLS = [
        "cmdline_length",
        "cmdline_entropy",
        "suspicious_token_count",
        "has_encoded_payload",
        "process_depth",
        "is_process_event",
        "parent_is_office",
        "proc_name_encoded",
    ]

    def __init__(
        self,
        contamination: float = 0.02,
        ngram_range: tuple   = (2, 4),
        max_features: int    = 2000,
        n_estimators: int    = 200,
        random_state: int    = 42,
    ):
        super().__init__("Process-TFIDF-IsolationForest")
        self.contamination = contamination
        self._tfidf_available = True
        self._tfidf  = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
        )
        self._scaler = StandardScaler()
        self._model  = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _get_cmdlines(self, features: pd.DataFrame) -> list[str]:
        col = "CommandLine" if "CommandLine" in features.columns else None
        if col:
            return features[col].fillna("").astype(str).tolist()
        return [""] * len(features)

    def _get_numeric(self, features: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.NUMERIC_COLS if c in features.columns]
        return features[cols].fillna(0).values.astype(float)

    def _build_matrix(self, features: pd.DataFrame, fit_tfidf: bool = False):
        cmdlines = self._get_cmdlines(features)
        numeric  = self._get_numeric(features)

        if fit_tfidf:
            tfidf_mat = self._tfidf.fit_transform(cmdlines)
            numeric   = self._scaler.fit_transform(numeric)
        else:
            tfidf_mat = self._tfidf.transform(cmdlines)
            numeric   = self._scaler.transform(numeric)

        # combine sparse tf-idf with dense numeric block
        return hstack([tfidf_mat, csr_matrix(numeric)])

    # ------------------------------------------------------------------
    # public api
    # ------------------------------------------------------------------

    def fit(self, features: pd.DataFrame) -> "ProcessDetector":
        cmdlines = self._get_cmdlines(features)
        non_empty = [c for c in cmdlines if c.strip()]

        if len(non_empty) < 5:
            # no usable command lines - fall back to numeric-only mode
            print(f"  [{self.name}] no command-line data; using numeric-only mode")
            self._tfidf_available = False
            numeric = self._get_numeric(features)
            X = self._scaler.fit_transform(numeric)
        else:
            self._tfidf_available = True
            X = self._build_matrix(features, fit_tfidf=True)

        self._model.fit(X)
        self._fitted = True
        vocab_info = f"vocab={len(self._tfidf.vocabulary_)}" if self._tfidf_available else "numeric-only"
        print(f"  [{self.name}] fitted on {len(features)} events  ({vocab_info})")
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before score()")
        if self._tfidf_available:
            X = self._build_matrix(features, fit_tfidf=False)
        else:
            numeric = self._get_numeric(features)
            X = self._scaler.transform(numeric)
        raw = -self._model.decision_function(X)
        return self._normalise_scores(raw)

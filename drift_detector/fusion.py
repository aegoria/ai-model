"""
fusion.py
---------
combines the four sub-detector scores into a single per-event anomaly score.

fusion strategies
-----------------
  weighted_mean   (default)
      each detector contributes proportionally to its assigned weight.
      best when you have domain knowledge about which signals matter most.

  max
      take the maximum sub-score.  guarantees that a strong signal from
      any one detector always surfaces - good for high-recall requirements.

  softmax_weighted
      apply softmax to the weights first (makes them sum to 1 regardless of
      raw values) then compute weighted mean.  useful during tuning when
      you want relative importance rather than absolute weights.

  geometric_mean
      geometric mean rewards events that score high across *multiple*
      detectors simultaneously.  reduces fps from single-detector noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Literal


FusionStrategy = Literal["weighted_mean", "max", "softmax_weighted", "geometric_mean"]

# default detector weights - can be overridden at construction time.
# higher weight = that detector's score influences the final score more.
DEFAULT_WEIGHTS = {
    "ueba":     0.25,
    "process":  0.35,   # highest: command-line anomalies are very reliable
    "lateral":  0.25,
    "temporal": 0.15,
}


class ScoreFusion:
    """
    merges per-event scores from multiple detectors into one anomaly score.

    parameters
    ----------
    weights  : dict[str, float]  optional
        detector name → weight.  values do not need to sum to 1.
    strategy : `FusionStrategy`
        how to combine scores.  see module docstring.
    threshold : float
        events with fused_score >= threshold are flagged as anomalous.
        applies only to the `flag()` helper; scoring itself is always 0-1.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        strategy: FusionStrategy          = "weighted_mean",
        threshold: float                  = 0.65,
    ):
        self.weights   = weights or DEFAULT_WEIGHTS.copy()
        self.strategy  = strategy
        self.threshold = threshold

    # ------------------------------------------------------------------
    # core fusion
    # ------------------------------------------------------------------

    def fuse(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        """
        parameters
        ----------
        scores : dict mapping detector name → 1-d score array (values in [0,1])

        returns
        -------
        fused : np.ndarray of shape (n_events,) with values in [0, 1]
        """
        if not scores:
            raise ValueError("scores dict is empty")

        # align keys to what was supplied
        keys     = list(scores.keys())
        raw_w    = np.array([self.weights.get(k, 1.0) for k in keys], dtype=float)
        matrix   = np.column_stack([scores[k] for k in keys])   # (n, n_detectors)

        if self.strategy == "weighted_mean":
            w      = raw_w / raw_w.sum()
            fused  = matrix @ w

        elif self.strategy == "max":
            fused  = matrix.max(axis=1)

        elif self.strategy == "softmax_weighted":
            exp_w  = np.exp(raw_w - raw_w.max())
            w      = exp_w / exp_w.sum()
            fused  = matrix @ w

        elif self.strategy == "geometric_mean":
            # add small epsilon to avoid zero-score products killing everything
            eps    = 1e-6
            fused  = np.exp(np.log(matrix + eps).mean(axis=1))

        else:
            raise ValueError(f"Unknown strategy: {self.strategy!r}")

        # clip to [0, 1] to handle any floating-point overshoot
        return np.clip(fused, 0.0, 1.0)

    # ------------------------------------------------------------------
    # convenience helpers
    # ------------------------------------------------------------------

    def flag(self, fused_scores: np.ndarray) -> np.ndarray:
        """return boolean array: true where fused_score >= threshold."""
        return fused_scores >= self.threshold

    def build_result_df(
        self,
        original_df: pd.DataFrame,
        sub_scores: dict[str, np.ndarray],
        fused: np.ndarray,
    ) -> pd.DataFrame:
        """
        attach all scores to the original event `DataFrame`.

        returns a copy with added columns:
            score_ueba, score_process, score_lateral, score_temporal,
            anomaly_score, is_anomaly
        """
        out = original_df.copy()

        for name, arr in sub_scores.items():
            out[f"score_{name}"] = arr

        out["anomaly_score"] = fused
        out["is_anomaly"]    = self.flag(fused)

        # human-readable severity band
        out["severity"] = pd.cut(
            fused,
            bins=[0.0, 0.40, 0.65, 0.85, 1.01],
            labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
            right=False,
        )

        return out

    def summary(self, result_df: pd.DataFrame) -> pd.DataFrame:
        """print a quick breakdown by severity band."""
        counts = result_df["severity"].value_counts().reindex(
            ["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0
        )
        total = len(result_df)
        print(f"\n{'─'*40}")
        print(f"  Drift Detection Summary  ({total} events)")
        print(f"{'─'*40}")
        for sev, cnt in counts.items():
            bar = "█" * int(cnt / max(total, 1) * 30)
            print(f"  {sev:<10} {cnt:>5}  {bar}")
        print(f"{'─'*40}")
        flagged = int(result_df["is_anomaly"].sum())
        print(f"  Flagged (≥ {self.threshold:.0%}): {flagged}  "
              f"({flagged/total*100:.1f}%)")
        print(f"{'─'*40}\n")
        return counts

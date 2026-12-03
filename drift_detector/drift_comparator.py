"""
drift_comparator.py
-------------------
compares a "recent" behavioral window against a stored baseline profile
to detect slow, gradual drift that stays under the per-event anomaly threshold.

the key insight
---------------
a single event with anomaly_score = 0.45 looks unremarkable.
but if the *distribution* of scores for user "alice" has shifted from a
weekly mean of 0.15 (baseline) to 0.40 (this week), that is a meaningful
trend - the classic slow-burn attacker or compromised credential.

statistical tests used
----------------------
  psi  (population stability index)
       industry-standard metric from credit risk for detecting distribution
       shift.  psi < 0.1 = stable, 0.1-0.2 = moderate change, > 0.2 = drift.
       applied to: score distributions, hour-of-day histograms, event-id histograms.

  ks   (kolmogorov-smirnov two-sample test)
       non-parametric test asking "do these two samples come from the same
       distribution?".  applied to all numeric behavioral features.

  z-score on means
       for each numeric feature, test whether the recent mean has shifted
       more than n standard deviations from the baseline mean.

  categorical novelty score
       fraction of categorical values in the recent window that were
       never observed in the baseline.  high novelty = new behaviour.

output
------
  `DriftReport`  - per-entity, per-feature drift assessment with:
      • drift_score     [0-1]  aggregate drift magnitude
      • drift_level     label  (stable / watch / drifting / critical)
      • contributing    list of features most responsible for drift
      • psi_scores      dict
      • ks_results      dict
      • z_scores        dict
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from baseline_profiler import EntityProfile, BaselineProfiler

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------

PSI_WATCH     = 0.10   # moderate distribution change
PSI_DRIFT     = 0.20   # significant drift
PSI_CRITICAL  = 0.35   # severe drift

KS_PVALUE     = 0.05   # ks test significance level
ZSCORE_WARN   = 2.0    # z-score threshold for mean shift warning
ZSCORE_DRIFT  = 3.5    # z-score threshold for mean shift alert

NOVELTY_WARN  = 0.15   # 15% new categorical values = worth noting
NOVELTY_DRIFT = 0.40   # 40% new categorical values = significant

# drift level bands (aggregate drift score)
DRIFT_STABLE   = 0.20
DRIFT_WATCH    = 0.40
DRIFT_DRIFTING = 0.65


# ---------------------------------------------------------------------------
# `DriftReport`
# ---------------------------------------------------------------------------

@dataclass
class DriftReport:
    """
    complete drift assessment for a single entity over a comparison window.
    """
    entity_name:   str
    entity_type:   str
    window_start:  str
    window_end:    str
    event_count:   int

    drift_score:   float         = 0.0     # 0-1 aggregate
    drift_level:   str           = "STABLE"
    contributing:  list[str]     = field(default_factory=list)

    psi_scores:    dict[str, float] = field(default_factory=dict)
    ks_results:    dict[str, dict]  = field(default_factory=dict)
    z_scores:      dict[str, float] = field(default_factory=dict)
    novelty_scores: dict[str, float] = field(default_factory=dict)

    hour_baseline: list[float]   = field(default_factory=list)
    hour_recent:   list[float]   = field(default_factory=list)
    dow_baseline:  list[float]   = field(default_factory=list)
    dow_recent:    list[float]   = field(default_factory=list)

    alerts:        list[str]     = field(default_factory=list)
    computed_at:   str           = ""

    def to_dict(self) -> dict:
        return {
            "entity_name":    self.entity_name,
            "entity_type":    self.entity_type,
            "window_start":   self.window_start,
            "window_end":     self.window_end,
            "event_count":    self.event_count,
            "drift_score":    round(self.drift_score, 4),
            "drift_level":    self.drift_level,
            "contributing":   self.contributing,
            "alerts":         self.alerts,
            "psi_scores":     {k: round(v, 4) for k, v in self.psi_scores.items()},
            "ks_significant": {k: v["significant"] for k, v in self.ks_results.items()},
            "z_scores":       {k: round(v, 3) for k, v in self.z_scores.items()},
            "novelty_scores": {k: round(v, 3) for k, v in self.novelty_scores.items()},
            "computed_at":    self.computed_at,
        }

    def summary(self) -> str:
        lines = [
            f"{'─'*55}",
            f"  Entity   : {self.entity_type}={self.entity_name!r}",
            f"  Window   : {self.window_start} → {self.window_end}  ({self.event_count} events)",
            f"  Drift    : {self.drift_score:.3f}  [{self.drift_level}]",
        ]
        if self.contributing:
            lines.append(f"  Drivers  : {', '.join(self.contributing[:5])}")
        for alert in self.alerts:
            lines.append(f"  ⚠  {alert}")
        lines.append(f"{'─'*55}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# `DriftComparator`
# ---------------------------------------------------------------------------

class DriftComparator:
    """
    compares recent behavioral windows against stored baseline profiles.

    parameters
    ----------
    profiler      : fitted `BaselineProfiler` with stored entity profiles
    min_events    : minimum recent events needed to run a comparison
    """

    def __init__(
        self,
        profiler:   BaselineProfiler,
        min_events: int = 10,
    ):
        self.profiler   = profiler
        self.min_events = min_events

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------

    def compare(
        self,
        recent_df:   pd.DataFrame,
        recent_feats: dict[str, pd.DataFrame] | None = None,
    ) -> list[DriftReport]:
        """
        run drift comparison for all entities found in recent_df.

        parameters
        ----------
        recent_df    : recent log window (last n days / hours)
        recent_feats : optional pre-built feature dict (from build_all_features)
                       if none, it will be built here

        returns
        -------
        list of `DriftReport` objects, sorted by drift_score descending
        """
        from features import build_all_features

        recent_df = _prepare_df(recent_df)

        if recent_feats is None:
            print("[Comparator] Building features for recent window ...")
            recent_feats = build_all_features(recent_df)

        # merge features into recent_df for easy per-entity access
        enriched = pd.concat(
            [recent_df.reset_index(drop=True)] +
            [v.reset_index(drop=True) for v in recent_feats.values()],
            axis=1,
        )

        entity_col = self._resolve_entity_col(enriched)
        entities   = enriched[entity_col].dropna().unique()

        reports = []
        for entity in entities:
            if entity not in self.profiler.profiles:
                continue   # no baseline for this entity; skip

            mask       = enriched[entity_col] == entity
            entity_df  = enriched[mask]

            if len(entity_df) < self.min_events:
                continue

            baseline = self.profiler.profiles[entity]
            report   = self._compare_entity(entity, baseline, entity_df)
            reports.append(report)

        reports.sort(key=lambda r: r.drift_score, reverse=True)
        self._print_summary(reports)
        return reports

    # ------------------------------------------------------------------
    # per-entity comparison
    # ------------------------------------------------------------------

    def _compare_entity(
        self,
        entity_name: str,
        baseline:    EntityProfile,
        recent:      pd.DataFrame,
    ) -> DriftReport:
        ts    = pd.to_datetime(recent["timestamp"], utc=True, errors="coerce").dropna()
        report = DriftReport(
            entity_name  = entity_name,
            entity_type  = baseline.entity_type,
            window_start = str(ts.min().date()) if len(ts) else "?",
            window_end   = str(ts.max().date()) if len(ts) else "?",
            event_count  = len(recent),
            computed_at  = datetime.now(timezone.utc).isoformat(),
        )

        component_scores = []

        # ── 1. temporal distribution drift ────────────────────────────
        if len(ts):
            hour_recent = np.bincount(ts.dt.hour.values, minlength=24).astype(float)
            dow_recent  = np.bincount(ts.dt.dayofweek.values, minlength=7).astype(float)
            _safe_normalise(hour_recent)
            _safe_normalise(dow_recent)

            report.hour_recent  = hour_recent.tolist()
            report.hour_baseline = baseline.hour_dist.tolist()
            report.dow_recent   = dow_recent.tolist()
            report.dow_baseline  = baseline.dow_dist.tolist()

            hour_psi = _psi(baseline.hour_dist, hour_recent, n_bins=24)
            dow_psi  = _psi(baseline.dow_dist,  dow_recent,  n_bins=7)

            report.psi_scores["hour_of_day"] = hour_psi
            report.psi_scores["day_of_week"] = dow_psi

            component_scores.append(min(hour_psi / PSI_CRITICAL, 1.0) * 0.15)
            component_scores.append(min(dow_psi  / PSI_CRITICAL, 1.0) * 0.10)

            if hour_psi > PSI_DRIFT:
                report.alerts.append(
                    f"Hour-of-day distribution shifted (PSI={hour_psi:.3f})"
                )
                report.contributing.append("hour_of_day")
            if dow_psi > PSI_DRIFT:
                report.alerts.append(
                    f"Day-of-week distribution shifted (PSI={dow_psi:.3f})"
                )
                report.contributing.append("day_of_week")

        # ── 2. event-id distribution drift ────────────────────────────
        if "event_id" in recent.columns and baseline.event_id_dist:
            eid_recent   = recent["event_id"].value_counts(normalize=True).to_dict()
            eid_psi      = _psi_categorical(baseline.event_id_dist, eid_recent)
            report.psi_scores["event_id"] = eid_psi
            component_scores.append(min(eid_psi / PSI_CRITICAL, 1.0) * 0.15)

            if eid_psi > PSI_DRIFT:
                report.alerts.append(
                    f"Event-ID mix changed (PSI={eid_psi:.3f}) - "
                    f"different activity types observed"
                )
                report.contributing.append("event_id_mix")

        # ── 3. numeric feature drift (ks + z-score) ───────────────────
        numeric_weight = 0.40 / max(len(baseline.numeric_stats), 1)

        for feat, bstats in baseline.numeric_stats.items():
            if feat not in recent.columns:
                continue
            recent_vals = pd.to_numeric(
                recent[feat], errors="coerce"
            ).dropna().values

            if len(recent_vals) < 5:
                continue

            baseline_sample = np.array(bstats.get("_sample", []))
            if len(baseline_sample) < 5:
                continue

            # ks test
            ks_stat, ks_p = scipy_stats.ks_2samp(baseline_sample, recent_vals)
            significant    = bool(ks_p < KS_PVALUE)
            report.ks_results[feat] = {
                "statistic":   round(float(ks_stat), 4),
                "p_value":     round(float(ks_p), 4),
                "significant": significant,
            }

            # z-score on mean shift
            baseline_std = max(bstats["std"], 1e-6)
            z = (recent_vals.mean() - bstats["mean"]) / (
                baseline_std / np.sqrt(len(recent_vals))
            )
            report.z_scores[feat] = round(float(z), 3)

            # combine into a component score
            feat_score = 0.0
            if significant:
                feat_score += ks_stat * 0.5
                if feat not in report.contributing:
                    report.contributing.append(feat)
            if abs(z) > ZSCORE_DRIFT:
                feat_score += min(abs(z) / 10.0, 0.5)
                alert_dir = "increased" if z > 0 else "decreased"
                report.alerts.append(
                    f"{feat} mean {alert_dir} by {abs(z):.1f}σ "
                    f"(baseline={bstats['mean']:.2f}, "
                    f"recent={recent_vals.mean():.2f})"
                )
                if feat not in report.contributing:
                    report.contributing.append(feat)

            component_scores.append(min(feat_score, 1.0) * numeric_weight)

        # ── 4. categorical novelty ─────────────────────────────────────
        cat_cols = ["NewProcessName", "ParentProcessName", "computer"]
        cat_weight = 0.20 / max(len(cat_cols), 1)

        for col in cat_cols:
            if col not in recent.columns or col not in baseline.cat_freqs:
                continue
            baseline_vals = set(baseline.cat_freqs[col].keys())
            recent_vals   = set(
                recent[col].dropna().astype(str).unique()
            )
            if not recent_vals:
                continue
            novelty = len(recent_vals - baseline_vals) / len(recent_vals)
            report.novelty_scores[col] = round(novelty, 4)
            component_scores.append(min(novelty / NOVELTY_DRIFT, 1.0) * cat_weight)

            if novelty > NOVELTY_DRIFT:
                new_vals = list(recent_vals - baseline_vals)[:5]
                report.alerts.append(
                    f"{col}: {novelty:.0%} new values never seen in baseline "
                    f"(e.g. {new_vals})"
                )
                if col not in report.contributing:
                    report.contributing.append(col)

        # ── aggregate ──────────────────────────────────────────────────
        report.drift_score = float(np.clip(sum(component_scores), 0.0, 1.0))
        report.drift_level = _drift_level(report.drift_score)

        return report

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _resolve_entity_col(self, df: pd.DataFrame) -> str:
        for col in ["SubjectUserName", "user", "computer"]:
            if col in df.columns:
                return col
        raise ValueError("No entity column found in recent DataFrame")

    def _print_summary(self, reports: list[DriftReport]) -> None:
        drifting = [r for r in reports if r.drift_level in ("DRIFTING", "CRITICAL")]
        watching  = [r for r in reports if r.drift_level == "WATCH"]
        stable    = [r for r in reports if r.drift_level == "STABLE"]

        print(f"\n{'═'*55}")
        print(f"  DRIFT COMPARISON SUMMARY  ({len(reports)} entities)")
        print(f"{'═'*55}")
        print(f"  CRITICAL/DRIFTING : {len(drifting)}")
        print(f"  WATCH             : {len(watching)}")
        print(f"  STABLE            : {len(stable)}")

        if drifting:
            print(f"\n  Top drifting entities:")
            for r in drifting[:5]:
                print(f"    • {r.entity_name:<20} score={r.drift_score:.3f}  "
                      f"[{r.drift_level}]")
                if r.contributing:
                    print(f"      drivers: {', '.join(r.contributing[:3])}")
        print(f"{'═'*55}\n")


# ---------------------------------------------------------------------------
# statistical helpers
# ---------------------------------------------------------------------------

def _psi(
    baseline: np.ndarray,
    recent:   np.ndarray,
    n_bins:   int = 10,
    eps:      float = 1e-8,
) -> float:
    """
    population stability index for two pre-binned distributions.
    inputs are normalised frequency arrays of the same length.
    """
    b = np.array(baseline, dtype=float) + eps
    r = np.array(recent,   dtype=float) + eps
    b /= b.sum()
    r /= r.sum()
    return float(np.sum((r - b) * np.log(r / b)))


def _psi_categorical(
    baseline: dict,
    recent:   dict,
    eps:      float = 1e-8,
) -> float:
    """psi for categorical distributions expressed as {value: frequency} dicts."""
    keys = set(baseline) | set(recent)
    b    = np.array([baseline.get(k, eps) for k in keys], dtype=float)
    r    = np.array([recent.get(k,   eps) for k in keys], dtype=float)
    b   /= b.sum()
    r   /= r.sum()
    return float(np.sum((r - b) * np.log(r / b)))


def _safe_normalise(arr: np.ndarray) -> None:
    """in-place normalisation; no-op if sum is zero."""
    total = arr.sum()
    if total > 0:
        arr /= total


def _drift_level(score: float) -> str:
    if score >= DRIFT_DRIFTING:
        return "CRITICAL"
    if score >= DRIFT_WATCH:
        return "DRIFTING"
    if score >= DRIFT_STABLE:
        return "WATCH"
    return "STABLE"


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["event_id"]  = pd.to_numeric(
        df.get("event_id", 0), errors="coerce"
    ).fillna(0).astype(int)
    return df

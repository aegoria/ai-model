"""
baseline_profiler.py
--------------------
aggregates historical log data into statistical behavioral profiles for
each entity (user, host, process).  these profiles are the "normal" ground
truth that the drift comparator measures against.

what is a behavioral profile?
------------------------------
for each entity we compute a set of distribution descriptors over a
historical window - not just means and stds, but full percentile vectors
and categorical frequency tables.  this lets the drift comparator detect:

  • shift in central tendency   (mean login hour drifts from 9 am to 11 pm)
  • shift in spread             (activity becomes more erratic)
  • shift in tail behaviour     (new extreme values appear)
  • categorical novelty         (new processes / hosts never seen before)

profile dimensions
------------------
  temporal  : hour-of-day distribution, day-of-week distribution,
               inter-event gap statistics
  volume    : events/day, events/hour, burst metrics
  process   : top-n process histogram, entropy of process diversity,
               suspicious-token rate
  auth      : logon success rate, unique host count, privilege use rate
  lateral   : avg fan-out, new-edge rate, privilege-logon rate
"""

from __future__ import annotations

import json
import os
import pickle
import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

# percentile breakpoints stored per numeric feature
_PERCENTILES = [5, 10, 25, 50, 75, 90, 95, 99]

# number of top values to keep in categorical histograms
_TOP_K_CATS = 20

# minimum events per entity to build a reliable profile
MIN_EVENTS_FOR_PROFILE = 10


# ---------------------------------------------------------------------------
# `EntityProfile`
# ---------------------------------------------------------------------------

class EntityProfile:
    """
    statistical behavioral profile for a single entity (user/host/process).

    stores:
      numeric_stats   : dict of feature → {mean, std, percentiles[], n}
      cat_freqs       : dict of feature → {value: relative_frequency}
      hour_dist       : 24-bin normalised histogram of activity by hour
      dow_dist        : 7-bin normalised histogram by day-of-week
      event_id_dist   : normalised histogram of windows event ids seen
      meta            : entity name, type, window dates, event count
    """

    def __init__(
        self,
        entity_name: str,
        entity_type: str = "user",
    ):
        self.entity_name  = entity_name
        self.entity_type  = entity_type
        self.numeric_stats: dict[str, dict] = {}
        self.cat_freqs:     dict[str, dict] = {}
        self.hour_dist:     np.ndarray      = np.zeros(24)
        self.dow_dist:      np.ndarray      = np.zeros(7)
        self.event_id_dist: dict[int, float] = {}
        self.meta: dict[str, Any] = {
            "entity_name":  entity_name,
            "entity_type":  entity_type,
            "event_count":  0,
            "window_start": None,
            "window_end":   None,
            "built_at":     None,
        }

    def summary(self) -> str:
        lines = [
            f"EntityProfile({self.entity_type}={self.entity_name!r})",
            f"  Events : {self.meta['event_count']}",
            f"  Window : {self.meta['window_start']} → {self.meta['window_end']}",
            f"  Numeric features : {list(self.numeric_stats.keys())}",
            f"  Categorical features : {list(self.cat_freqs.keys())}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"<EntityProfile {self.entity_type}={self.entity_name!r} "
                f"n={self.meta['event_count']}>")


# ---------------------------------------------------------------------------
# `BaselineProfiler`
# ---------------------------------------------------------------------------

class BaselineProfiler:
    """
    builds and persists a collection of `EntityProfile` objects from a
    historical log `DataFrame`.

    parameters
    ----------
    entity_col    : which column identifies the entity (default: `SubjectUserName`)
    entity_type   : label for the entity type ('user', 'host', etc.)
    min_events    : minimum events required to build a profile for an entity
    profile_dir   : where to save/load profiles on disk
    """

    def __init__(
        self,
        entity_col:  str = "SubjectUserName",
        entity_type: str = "user",
        min_events:  int = MIN_EVENTS_FOR_PROFILE,
        profile_dir: str = "./profiles",
    ):
        self.entity_col  = entity_col
        self.entity_type = entity_type
        self.min_events  = min_events
        self.profile_dir = Path(profile_dir)
        self.profiles:   dict[str, EntityProfile] = {}
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # build
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "BaselineProfiler":
        """
        build profiles for every entity in df that has >= min_events records.

        parameters
        ----------
        df : parsed log `DataFrame` (output of parse_logs.py or `LogStore`)
        """
        df = self._prepare(df)

        entity_col = self._resolve_entity_col(df)
        entities   = df[entity_col].dropna().unique()

        print(f"[Profiler] Building profiles for {len(entities)} entities ...")
        built = 0

        for entity in entities:
            mask        = df[entity_col] == entity
            entity_df   = df[mask]

            if len(entity_df) < self.min_events:
                continue

            profile = self._build_profile(entity, entity_df)
            self.profiles[entity] = profile
            built += 1

        print(f"[Profiler] Built {built} profiles  "
              f"({len(entities) - built} entities had < {self.min_events} events)")
        return self

    def _build_profile(
        self,
        entity_name: str,
        df: pd.DataFrame,
    ) -> EntityProfile:
        """compute all statistics for one entity."""
        profile = EntityProfile(entity_name, self.entity_type)
        ts      = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()

        # ── meta ──────────────────────────────────────────────────────
        profile.meta.update({
            "event_count":  len(df),
            "window_start": str(ts.min().date()) if len(ts) else None,
            "window_end":   str(ts.max().date()) if len(ts) else None,
            "built_at":     datetime.now(timezone.utc).isoformat(),
        })

        # ── temporal distributions ─────────────────────────────────────
        if len(ts):
            hours = ts.dt.hour.values
            dows  = ts.dt.dayofweek.values
            profile.hour_dist = np.bincount(hours, minlength=24).astype(float)
            profile.dow_dist  = np.bincount(dows,  minlength=7).astype(float)
            # normalise to relative frequencies
            if profile.hour_dist.sum() > 0:
                profile.hour_dist /= profile.hour_dist.sum()
            if profile.dow_dist.sum() > 0:
                profile.dow_dist  /= profile.dow_dist.sum()

        # ── event id distribution ──────────────────────────────────────
        if "event_id" in df.columns:
            counts = df["event_id"].value_counts(normalize=True)
            profile.event_id_dist = counts.to_dict()

        # ── numeric feature stats ──────────────────────────────────────
        numeric_cols = [
            "user_logon_rate_1h", "user_failed_logon_1h",
            "user_unique_hosts_1h", "user_priv_use_1h",
            "user_process_diversity",
            "cmdline_length", "cmdline_entropy", "suspicious_token_count",
            "src_out_degree_1h", "dst_in_degree_1h",
            "seconds_since_prev", "events_last_5min",
        ]
        for col in numeric_cols:
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna().values
            if len(vals) < 2:
                continue
            profile.numeric_stats[col] = {
                "mean":        float(vals.mean()),
                "std":         float(vals.std()),
                "min":         float(vals.min()),
                "max":         float(vals.max()),
                "n":           len(vals),
                "percentiles": {
                    p: float(np.percentile(vals, p)) for p in _PERCENTILES
                },
                # store raw sample (capped at 500) for ks test later
                "_sample": vals[:500].tolist(),
            }

        # ── categorical frequency tables ───────────────────────────────
        cat_cols = ["NewProcessName", "ParentProcessName", "computer", "channel"]
        for col in cat_cols:
            if col not in df.columns:
                continue
            counts = (
                df[col].dropna()
                       .astype(str)
                       .value_counts(normalize=True)
                       .head(_TOP_K_CATS)
            )
            profile.cat_freqs[col] = counts.to_dict()

        # ── volume stats ───────────────────────────────────────────────
        if len(ts) > 1:
            days_span = max((ts.max() - ts.min()).days, 1)
            profile.numeric_stats["events_per_day"] = {
                "mean": len(df) / days_span,
                "std":  0.0,
                "n":    len(df),
                "percentiles": {p: len(df) / days_span for p in _PERCENTILES},
                "_sample": [len(df) / days_span],
            }

        return profile

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def save(self, path: str | None = None) -> str:
        """pickle all profiles to disk."""
        out = path or str(self.profile_dir / "baseline_profiles.pkl")
        with open(out, "wb") as f:
            pickle.dump(self.profiles, f)
        print(f"[Profiler] Saved {len(self.profiles)} profiles → {out}")
        return out

    def load(self, path: str | None = None) -> "BaselineProfiler":
        """load profiles from disk."""
        src = path or str(self.profile_dir / "baseline_profiles.pkl")
        with open(src, "rb") as f:
            self.profiles = pickle.load(f)
        print(f"[Profiler] Loaded {len(self.profiles)} profiles from {src}")
        return self

    def save_json(self, path: str | None = None) -> str:
        """
        export a human-readable json summary (no raw samples - just stats).
        useful for auditing what the baseline looks like.
        """
        out = path or str(self.profile_dir / "baseline_summary.json")
        summary = {}
        for name, p in self.profiles.items():
            summary[name] = {
                "meta":          p.meta,
                "hour_dist":     p.hour_dist.tolist(),
                "dow_dist":      p.dow_dist.tolist(),
                "event_id_dist": {str(k): v for k, v in p.event_id_dist.items()},
                "numeric_stats": {
                    feat: {k: v for k, v in stats.items() if k != "_sample"}
                    for feat, stats in p.numeric_stats.items()
                },
                "cat_freqs":     p.cat_freqs,
            }
        with open(out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Profiler] JSON summary → {out}")
        return out

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["event_id"]  = pd.to_numeric(df.get("event_id", 0),
                                         errors="coerce").fillna(0).astype(int)
        return df

    def _resolve_entity_col(self, df: pd.DataFrame) -> str:
        """fall back gracefully if the preferred entity column is missing."""
        for col in [self.entity_col, "SubjectUserName", "user", "computer"]:
            if col in df.columns:
                return col
        raise ValueError(
            f"No entity column found. Tried: "
            f"{[self.entity_col, 'SubjectUserName', 'user', 'computer']}"
        )

    def profile_count(self) -> int:
        return len(self.profiles)

    def entity_names(self) -> list[str]:
        return sorted(self.profiles.keys())


# ---------------------------------------------------------------------------
# aggregated training dataset builder
# ---------------------------------------------------------------------------

class AggregatedTrainer:
    """
    trains the secondary model (all four detectors) on aggregated data
    from multiple log files / date ranges via the `LogStore`.

    handles:
      - loading n days of logs as a single training corpus
      - splitting into train (older) / validation (recent) windows
      - fitting `BaselineProfiler` + `DriftDetectionPipeline` together
      - saving everything to a versioned checkpoint directory

    parameters
    ----------
    store          : `LogStore` instance
    train_days     : number of days to use as training data
    val_days       : number of most-recent days to hold out for validation
    checkpoint_dir : where to write trained artifacts
    """

    def __init__(
        self,
        store,
        train_days:     int = 21,
        val_days:       int = 7,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.store          = store
        self.train_days     = train_days
        self.val_days       = val_days
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        contamination: float = 0.02,
        threshold:     float = 0.65,
    ) -> dict:
        """
        full training run.

        returns
        -------
        dict with keys: pipeline, profiler, train_df, val_df, metrics
        """
        from pipeline          import DriftDetectionPipeline
        from features          import build_all_features

        print("\n" + "═"*60)
        print("  AGGREGATED TRAINING RUN")
        print("═"*60)

        # 1. load data
        today      = datetime.now(timezone.utc).date()
        val_start  = today - timedelta(days=self.val_days)
        train_end  = val_start - timedelta(days=1)
        train_start = train_end - timedelta(days=self.train_days)

        print(f"\n  Train window : {train_start} → {train_end} ({self.train_days} days)")
        print(f"  Val window   : {val_start} → {today} ({self.val_days} days)\n")

        train_df = self.store.get_date_range(
            str(train_start), str(train_end)
        )
        val_df = self.store.get_date_range(
            str(val_start), str(today)
        )

        if train_df.empty:
            print("  [!] No training data found in store. "
                  "Using available data in transductive mode.")
            available = self.store.available_dates()
            if not available:
                raise RuntimeError("Log store is empty. Ingest logs first.")
            train_df = self.store.get_date_range(available[0], available[-1])
            val_df   = train_df.copy()

        print(f"  Training events : {len(train_df):,}")
        print(f"  Validation events: {len(val_df):,}")

        # 2. build baseline profiles
        print("\n  Building baseline profiles ...")
        profiler = BaselineProfiler(profile_dir=str(self.checkpoint_dir / "profiles"))
        # feature-enrich training data before profiling
        train_feats = build_all_features(train_df)
        train_enriched = pd.concat(
            [train_df.reset_index(drop=True)] +
            [v.reset_index(drop=True) for v in train_feats.values()],
            axis=1
        )
        profiler.fit(train_enriched)
        profiler.save()
        profiler.save_json()

        # 3. train all detectors
        print("\n  Training detectors ...")
        pipeline = DriftDetectionPipeline(
            contamination=contamination,
            threshold=threshold,
        )
        pipeline.run_incremental(train_df, val_df)   # fit on train, score val
        pipeline.save_models(str(self.checkpoint_dir / "models"))

        # 4. validation metrics
        print("\n  Computing validation metrics ...")
        metrics = self._compute_val_metrics(pipeline, val_df)
        self._save_metrics(metrics)

        print("\n  ✓ Training complete")
        print(f"  Checkpoint directory: {self.checkpoint_dir}")
        print("═"*60 + "\n")

        return {
            "pipeline": pipeline,
            "profiler": profiler,
            "train_df": train_df,
            "val_df":   val_df,
            "metrics":  metrics,
        }

    def _compute_val_metrics(
        self,
        pipeline,
        val_df: pd.DataFrame,
    ) -> dict:
        """basic validation stats: score distribution, flagging rate."""
        result = pipeline.run(val_df)
        flagged = result["is_anomaly"].sum()
        return {
            "val_events":        len(result),
            "flagged":           int(flagged),
            "flag_rate":         round(flagged / max(len(result), 1), 4),
            "mean_score":        round(float(result["anomaly_score"].mean()), 4),
            "p95_score":         round(float(result["anomaly_score"].quantile(0.95)), 4),
            "p99_score":         round(float(result["anomaly_score"].quantile(0.99)), 4),
            "severity_counts":   result["severity"].value_counts().to_dict(),
            "computed_at":       datetime.now(timezone.utc).isoformat(),
        }

    def _save_metrics(self, metrics: dict) -> None:
        path = self.checkpoint_dir / "val_metrics.json"
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"\n  Validation metrics saved → {path}")
        print(f"  Flag rate: {metrics['flag_rate']:.1%}  |  "
              f"Mean score: {metrics['mean_score']:.3f}  |  "
              f"P99: {metrics['p99_score']:.3f}")

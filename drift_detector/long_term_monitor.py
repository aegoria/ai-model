"""
long_term_monitor.py
--------------------
Periodic evaluation script that tracks behavioral drift scores over time
and flags unusual *long-term* patterns that would be invisible to the
per-event anomaly scorer.

The problem it solves
---------------------
An attacker compromising credentials gradually over weeks will:
  • Never trigger a single-event anomaly alert
  • But leave a slowly rising drift score across multiple comparison windows

This monitor:
  1. Runs a drift comparison for each evaluation period
  2. Stores the drift score for every entity in a time-series ledger
  3. Applies four slow-drift detection algorithms to the ledger
  4. Emits alerts when any algorithm fires

Detection algorithms
--------------------
  TREND_SLOPE
      Linear regression on the last N drift-score observations.
      Fires when slope > threshold (continuously rising score).

  THRESHOLD_CROSSINGS
      Counts how many of the last N windows exceeded the WATCH level.
      Fires when the count exceeds a configurable fraction.

  EWMA_DEVIATION
      Exponentially-weighted moving average control chart (similar to
      CUSUM).  Fires when recent score deviates significantly from the
      smoothed baseline.  Catches sudden step changes after long calm.

  STREAK_DETECTOR
      Counts consecutive windows above WATCH.  Fires on long streaks.
      Catches slow ramp-ups that individually look benign.

Ledger format (CSV)
-------------------
  entity_name, entity_type, window_start, window_end,
  drift_score, drift_level, event_count, computed_at,
  top_driver_1, top_driver_2, top_driver_3

Running the monitor
-------------------
  # One-shot evaluation (add to cron)
  python long_term_monitor.py

  # Force a full re-evaluation of all available data
  python long_term_monitor.py --reprocess-all

  # Custom comparison window (compare last 3 days vs baseline)
  python long_term_monitor.py --recent-days 3

  # Print the drift ledger for a specific user
  python long_term_monitor.py --show-entity wardog
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_STORE_ROOT    = "./log_store"
DEFAULT_PROFILE_DIR   = "./checkpoints/profiles"
DEFAULT_LEDGER_PATH   = "./drift_ledger.csv"
DEFAULT_ALERTS_PATH   = "./long_term_alerts.json"
DEFAULT_RECENT_DAYS   = 1        # compare last N days vs baseline
DEFAULT_BASELINE_DAYS = 14       # baseline window size

# Slow-drift algorithm thresholds
TREND_SLOPE_WARN     = 0.02      # drift score rising by 0.02/window = WARN
TREND_SLOPE_ALERT    = 0.05      # rising by 0.05/window = ALERT
CROSSING_FRAC_WARN   = 0.40      # 40% of last N windows above WATCH
CROSSING_FRAC_ALERT  = 0.65      # 65% of windows above WATCH
EWMA_ALPHA           = 0.3       # EWMA smoothing factor
EWMA_SIGMA_WARN      = 2.0       # EWMA deviation threshold
EWMA_SIGMA_ALERT     = 3.0
STREAK_WARN          = 3         # 3 consecutive WATCH+ windows
STREAK_ALERT         = 5         # 5 consecutive WATCH+ windows
MIN_WINDOWS_FOR_TREND = 4        # need at least this many data points


# ---------------------------------------------------------------------------
# LongTermMonitor
# ---------------------------------------------------------------------------

class LongTermMonitor:
    """
    Periodic behavioral drift tracker with slow-drift detection.

    Parameters
    ----------
    store_root      : LogStore directory
    profile_dir     : directory containing saved EntityProfile objects
    ledger_path     : CSV file where drift history is accumulated
    alerts_path     : JSON file where long-term alerts are written
    recent_days     : how many days to treat as "recent" per evaluation
    baseline_days   : how many days to use as baseline window
    """

    def __init__(
        self,
        store_root:    str = DEFAULT_STORE_ROOT,
        profile_dir:   str = DEFAULT_PROFILE_DIR,
        ledger_path:   str = DEFAULT_LEDGER_PATH,
        alerts_path:   str = DEFAULT_ALERTS_PATH,
        recent_days:   int = DEFAULT_RECENT_DAYS,
        baseline_days: int = DEFAULT_BASELINE_DAYS,
    ):
        from log_store          import LogStore
        from baseline_profiler  import BaselineProfiler
        from drift_comparator   import DriftComparator

        self.store         = LogStore(store_root)
        self.profiler      = BaselineProfiler(profile_dir=profile_dir)
        self.recent_days   = recent_days
        self.baseline_days = baseline_days
        self.ledger_path   = Path(ledger_path)
        self.alerts_path   = Path(alerts_path)

        # Load existing profiles (may be empty on first run)
        profile_pkl = Path(profile_dir) / "baseline_profiles.pkl"
        if profile_pkl.exists():
            self.profiler.load()
        else:
            print(f"[Monitor] No profiles found at {profile_pkl}. "
                  "Run AggregatedTrainer.run() first.")

        self._comparator = DriftComparator(self.profiler)

    # ------------------------------------------------------------------
    # Main evaluation cycle
    # ------------------------------------------------------------------

    def evaluate(self, reference_date: str | None = None) -> dict:
        """
        Run one evaluation cycle:
          1. Load recent window
          2. Compare against baseline profiles
          3. Append results to drift ledger
          4. Run slow-drift detection on ledger
          5. Emit alerts

        Parameters
        ----------
        reference_date : 'YYYY-MM-DD' — treat this as "today" (for back-testing)
                         None = use actual today

        Returns
        -------
        dict with keys: reports, slow_drift_alerts, ledger_df
        """
        t0   = time.perf_counter()
        today = (
            pd.Timestamp(reference_date, tz="UTC").date()
            if reference_date
            else datetime.now(timezone.utc).date()
        )

        _banner(f"Long-Term Monitor  —  {today}")

        # 1. Load recent window
        recent_start = today - timedelta(days=self.recent_days)
        print(f"[Monitor] Loading recent window: {recent_start} → {today}")
        recent_df = self.store.get_date_range(str(recent_start), str(today))

        if recent_df.empty:
            print("[Monitor] No recent data found. Skipping evaluation.")
            return {"reports": [], "slow_drift_alerts": [], "ledger_df": pd.DataFrame()}

        # 2. Drift comparison
        print(f"[Monitor] Comparing {len(recent_df)} events against baseline profiles ...")
        reports = self._comparator.compare(recent_df)

        # 3. Append to ledger
        self._append_to_ledger(reports, today)
        ledger_df = self._load_ledger()

        # 4. Slow-drift detection
        print("[Monitor] Running slow-drift detectors on ledger ...")
        slow_alerts = self._detect_slow_drift(ledger_df)

        # 5. Save alerts
        self._save_alerts(slow_alerts, today)

        elapsed = time.perf_counter() - t0
        _banner(f"Evaluation complete in {elapsed:.1f}s")
        self._print_alert_summary(slow_alerts)

        return {
            "reports":           reports,
            "slow_drift_alerts": slow_alerts,
            "ledger_df":         ledger_df,
        }

    # ------------------------------------------------------------------
    # Slow-drift detection algorithms
    # ------------------------------------------------------------------

    def _detect_slow_drift(self, ledger: pd.DataFrame) -> list[dict]:
        """
        Apply all four slow-drift algorithms to the drift ledger.
        Returns a list of alert dicts.
        """
        if ledger.empty or "entity_name" not in ledger.columns:
            return []

        alerts   = []
        entities = ledger["entity_name"].unique()

        for entity in entities:
            edf = (
                ledger[ledger["entity_name"] == entity]
                .sort_values("window_end")
                .copy()
            )
            scores = edf["drift_score"].values
            levels = edf["drift_level"].values

            if len(scores) < 2:
                continue

            # ── Algorithm 1: Trend slope ──────────────────────────────
            slope_alert = self._trend_slope(entity, scores, edf)
            if slope_alert:
                alerts.append(slope_alert)

            # ── Algorithm 2: Threshold crossings ──────────────────────
            cross_alert = self._threshold_crossings(entity, levels, edf)
            if cross_alert:
                alerts.append(cross_alert)

            # ── Algorithm 3: EWMA deviation ───────────────────────────
            ewma_alert = self._ewma_control_chart(entity, scores, edf)
            if ewma_alert:
                alerts.append(ewma_alert)

            # ── Algorithm 4: Streak detector ──────────────────────────
            streak_alert = self._streak_detector(entity, levels, edf)
            if streak_alert:
                alerts.append(streak_alert)

        return alerts

    def _trend_slope(
        self,
        entity: str,
        scores: np.ndarray,
        edf:    pd.DataFrame,
    ) -> dict | None:
        if len(scores) < MIN_WINDOWS_FOR_TREND:
            return None

        x     = np.arange(len(scores), dtype=float)
        slope, intercept, r, p, se = np.polyfit(x, scores, 1, full=False), *[0]*4
        slope = np.polyfit(x, scores, 1)[0]

        level = None
        if slope >= TREND_SLOPE_ALERT:
            level = "ALERT"
        elif slope >= TREND_SLOPE_WARN:
            level = "WARN"

        if level is None:
            return None

        # Trend projection: if it continues, when does it hit DRIFTING?
        current  = scores[-1]
        from drift_comparator import DRIFT_DRIFTING
        windows_to_drift = (
            int((DRIFT_DRIFTING - current) / slope)
            if slope > 0 and current < DRIFT_DRIFTING
            else None
        )

        drivers = _get_top_drivers(edf)
        return {
            "algorithm":         "TREND_SLOPE",
            "level":             level,
            "entity":            entity,
            "entity_type":       edf["entity_type"].iloc[-1],
            "message":           (
                f"Drift score rising at +{slope:.4f}/window over "
                f"{len(scores)} evaluation windows "
                + (f"— projected to reach DRIFTING in {windows_to_drift} windows"
                   if windows_to_drift else "")
            ),
            "slope":             round(float(slope), 5),
            "current_score":     round(float(current), 4),
            "windows_analysed":  len(scores),
            "top_drivers":       drivers,
            "last_window_end":   str(edf["window_end"].iloc[-1]),
        }

    def _threshold_crossings(
        self,
        entity: str,
        levels: np.ndarray,
        edf:    pd.DataFrame,
    ) -> dict | None:
        watch_set = {"WATCH", "DRIFTING", "CRITICAL"}
        n_recent  = min(len(levels), 10)
        recent_lv = levels[-n_recent:]
        crossings = sum(1 for lv in recent_lv if lv in watch_set)
        frac      = crossings / n_recent

        level = None
        if frac >= CROSSING_FRAC_ALERT:
            level = "ALERT"
        elif frac >= CROSSING_FRAC_WARN:
            level = "WARN"

        if level is None:
            return None

        drivers = _get_top_drivers(edf)
        return {
            "algorithm":        "THRESHOLD_CROSSINGS",
            "level":            level,
            "entity":           entity,
            "entity_type":      edf["entity_type"].iloc[-1],
            "message":          (
                f"{crossings}/{n_recent} recent windows ({frac:.0%}) "
                f"above WATCH threshold"
            ),
            "crossing_fraction": round(frac, 3),
            "windows_checked":  n_recent,
            "top_drivers":      drivers,
            "last_window_end":  str(edf["window_end"].iloc[-1]),
        }

    def _ewma_control_chart(
        self,
        entity: str,
        scores: np.ndarray,
        edf:    pd.DataFrame,
    ) -> dict | None:
        if len(scores) < 4:
            return None

        # Compute EWMA
        ewma = np.zeros_like(scores)
        ewma[0] = scores[0]
        for i in range(1, len(scores)):
            ewma[i] = EWMA_ALPHA * scores[i] + (1 - EWMA_ALPHA) * ewma[i - 1]

        # Compute control limits from first half (assumed stable)
        half     = max(len(scores) // 2, 2)
        base_std = np.std(ewma[:half]) + 1e-8
        base_mu  = ewma[:half].mean()

        recent_ewma = ewma[-1]
        deviation   = (recent_ewma - base_mu) / base_std

        level = None
        if deviation >= EWMA_SIGMA_ALERT:
            level = "ALERT"
        elif deviation >= EWMA_SIGMA_WARN:
            level = "WARN"

        if level is None:
            return None

        drivers = _get_top_drivers(edf)
        return {
            "algorithm":       "EWMA_DEVIATION",
            "level":           level,
            "entity":          entity,
            "entity_type":     edf["entity_type"].iloc[-1],
            "message":         (
                f"EWMA drift score {deviation:.1f}σ above smoothed baseline "
                f"(ewma={recent_ewma:.3f}, baseline_mu={base_mu:.3f})"
            ),
            "ewma_current":    round(float(recent_ewma), 4),
            "baseline_mu":     round(float(base_mu), 4),
            "sigma_deviation": round(float(deviation), 3),
            "top_drivers":     drivers,
            "last_window_end": str(edf["window_end"].iloc[-1]),
        }

    def _streak_detector(
        self,
        entity: str,
        levels: np.ndarray,
        edf:    pd.DataFrame,
    ) -> dict | None:
        watch_set = {"WATCH", "DRIFTING", "CRITICAL"}
        streak    = 0
        for lv in reversed(levels):
            if lv in watch_set:
                streak += 1
            else:
                break

        level = None
        if streak >= STREAK_ALERT:
            level = "ALERT"
        elif streak >= STREAK_WARN:
            level = "WARN"

        if level is None:
            return None

        drivers = _get_top_drivers(edf)
        return {
            "algorithm":      "STREAK_DETECTOR",
            "level":          level,
            "entity":         entity,
            "entity_type":    edf["entity_type"].iloc[-1],
            "message":        (
                f"{streak} consecutive evaluation windows above WATCH "
                f"(latest level: {levels[-1]})"
            ),
            "streak_length":  streak,
            "current_level":  levels[-1],
            "top_drivers":    drivers,
            "last_window_end": str(edf["window_end"].iloc[-1]),
        }

    # ------------------------------------------------------------------
    # Ledger management
    # ------------------------------------------------------------------

    def _append_to_ledger(
        self,
        reports: list,
        today,
    ) -> None:
        rows = []
        for r in reports:
            drivers = r.contributing[:3] + [""] * (3 - min(len(r.contributing), 3))
            rows.append({
                "entity_name":  r.entity_name,
                "entity_type":  r.entity_type,
                "window_start": r.window_start,
                "window_end":   r.window_end,
                "drift_score":  round(r.drift_score, 4),
                "drift_level":  r.drift_level,
                "event_count":  r.event_count,
                "computed_at":  r.computed_at,
                "top_driver_1": drivers[0],
                "top_driver_2": drivers[1],
                "top_driver_3": drivers[2],
            })

        if not rows:
            return

        new_df = pd.DataFrame(rows)
        if self.ledger_path.exists():
            existing = pd.read_csv(self.ledger_path)
            combined = pd.concat([existing, new_df], ignore_index=True)
            # Deduplicate on entity + window
            combined = combined.drop_duplicates(
                subset=["entity_name", "window_start", "window_end"],
                keep="last",
            )
        else:
            combined = new_df

        combined.to_csv(self.ledger_path, index=False)
        print(f"[Monitor] Ledger updated ({len(combined)} total records) → {self.ledger_path}")

    def _load_ledger(self) -> pd.DataFrame:
        if not self.ledger_path.exists():
            return pd.DataFrame()
        df = pd.read_csv(self.ledger_path)
        df["drift_score"] = pd.to_numeric(df["drift_score"], errors="coerce").fillna(0)
        return df

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------

    def _save_alerts(self, alerts: list[dict], today) -> None:
        existing = []
        if self.alerts_path.exists():
            with open(self.alerts_path) as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []

        # Add run metadata
        run_record = {
            "run_date":     str(today),
            "run_at":       datetime.now(timezone.utc).isoformat(),
            "alert_count":  len(alerts),
            "alerts":       alerts,
        }
        existing.append(run_record)

        with open(self.alerts_path, "w") as f:
            json.dump(existing, f, indent=2, default=str)

        print(f"[Monitor] Alerts saved → {self.alerts_path}")

    def _print_alert_summary(self, alerts: list[dict]) -> None:
        if not alerts:
            print("\n[Monitor] No long-term drift alerts fired.\n")
            return

        hard  = [a for a in alerts if a["level"] == "ALERT"]
        soft  = [a for a in alerts if a["level"] == "WARN"]

        print(f"\n{'━'*55}")
        print(f"  LONG-TERM DRIFT ALERTS  ({len(alerts)} total)")
        print(f"{'━'*55}")
        print(f"  ALERT : {len(hard)}")
        print(f"  WARN  : {len(soft)}")
        print()

        for a in sorted(alerts, key=lambda x: x["level"] == "ALERT", reverse=True):
            icon = "🔴" if a["level"] == "ALERT" else "🟡"
            print(f"  {icon}  [{a['algorithm']}]  {a['entity']}")
            print(f"     {a['message']}")
            if a.get("top_drivers"):
                print(f"     Drivers: {', '.join(d for d in a['top_drivers'] if d)}")
            print()
        print(f"{'━'*55}\n")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def show_entity(self, entity_name: str, tail: int = 20) -> None:
        """Print the drift history for a specific entity."""
        ledger = self._load_ledger()
        if ledger.empty:
            print("[Monitor] Ledger is empty.")
            return

        edf = ledger[ledger["entity_name"] == entity_name].tail(tail)
        if edf.empty:
            print(f"[Monitor] No ledger entries for entity '{entity_name}'")
            return

        print(f"\n  Drift history for: {entity_name}")
        print(f"  {'─'*60}")
        for _, row in edf.iterrows():
            bar   = _score_bar(row["drift_score"])
            level = row["drift_level"]
            icon  = {"STABLE": "·", "WATCH": "▲", "DRIFTING": "▶", "CRITICAL": "◆"}.get(level, "?")
            drivers = ", ".join(
                str(d) for d in [row.get("top_driver_1",""), row.get("top_driver_2",""),
                             row.get("top_driver_3","")] if d and str(d) not in ("", "nan")
            )
            print(f"  {row['window_end']}  {bar}  {row['drift_score']:.3f}  "
                  f"{icon} {level:<10}  {drivers}")
        print()

    def drift_leaderboard(self, top_n: int = 10) -> pd.DataFrame:
        """Return the top-N most-drifting entities by recent average score."""
        ledger = self._load_ledger()
        if ledger.empty:
            return pd.DataFrame()

        summary = (
            ledger.groupby("entity_name")
                  .agg(
                      mean_drift=("drift_score", "mean"),
                      max_drift =("drift_score", "max"),
                      windows   =("drift_score", "count"),
                      latest    =("window_end",  "max"),
                  )
                  .sort_values("mean_drift", ascending=False)
                  .head(top_n)
                  .reset_index()
        )
        print(f"\n  Drift Leaderboard (top {top_n})")
        print(f"  {'─'*55}")
        print(summary.to_string(index=False))
        print()
        return summary

    def generate_report(self, output_path: str = "./monitor_report.json") -> str:
        """Write a full JSON report of current monitor state."""
        ledger  = self._load_ledger()
        lb      = self.drift_leaderboard(top_n=20)

        report = {
            "generated_at":    datetime.now(timezone.utc).isoformat(),
            "ledger_records":  len(ledger),
            "entities_tracked": int(ledger["entity_name"].nunique()) if not ledger.empty else 0,
            "leaderboard":     lb.to_dict("records") if not lb.empty else [],
            "level_counts": (
                ledger["drift_level"].value_counts().to_dict()
                if not ledger.empty else {}
            ),
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[Monitor] Report saved → {output_path}")
        return output_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_top_drivers(edf: pd.DataFrame, n: int = 3) -> list[str]:
    drivers = []
    for col in ["top_driver_1", "top_driver_2", "top_driver_3"]:
        if col in edf.columns:
            val = edf[col].iloc[-1]
            if isinstance(val, str) and val:
                drivers.append(val)
    return drivers[:n]


def _score_bar(score: float, width: int = 15) -> str:
    filled = int(score * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _banner(title: str) -> None:
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Long-term behavioral drift monitor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--store-root",      default=DEFAULT_STORE_ROOT)
    p.add_argument("--profile-dir",     default=DEFAULT_PROFILE_DIR)
    p.add_argument("--ledger-path",     default=DEFAULT_LEDGER_PATH)
    p.add_argument("--alerts-path",     default=DEFAULT_ALERTS_PATH)
    p.add_argument("--recent-days",     type=int,  default=DEFAULT_RECENT_DAYS)
    p.add_argument("--baseline-days",   type=int,  default=DEFAULT_BASELINE_DAYS)
    p.add_argument("--reference-date",  default=None,
                   help="YYYY-MM-DD — treat as today (for backtesting)")
    p.add_argument("--show-entity",     default=None,
                   help="Print drift history for a specific entity and exit")
    p.add_argument("--leaderboard",     action="store_true",
                   help="Print the drift leaderboard and exit")
    p.add_argument("--report",          default=None,
                   help="Write a JSON report to this path and exit")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    monitor = LongTermMonitor(
        store_root    = args.store_root,
        profile_dir   = args.profile_dir,
        ledger_path   = args.ledger_path,
        alerts_path   = args.alerts_path,
        recent_days   = args.recent_days,
        baseline_days = args.baseline_days,
    )

    if args.show_entity:
        monitor.show_entity(args.show_entity)
        sys.exit(0)

    if args.leaderboard:
        monitor.drift_leaderboard()
        sys.exit(0)

    if args.report:
        monitor.generate_report(args.report)
        sys.exit(0)

    monitor.evaluate(reference_date=args.reference_date)

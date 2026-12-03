"""
batch_runner.py
---------------
scheduled batch job that:
  1. ingests new log files into the `LogStore`
  2. loads a rolling baseline window (default: last 7 days)
  3. fits all detectors on the baseline
  4. scores the current batch (today's events or a supplied file)
  5. saves scored results + model checkpoints
  6. prints a summary report

run modes
---------
  # score today's events against last 7 days of baseline
  python batch_runner.py --ingest logs/audit_today.json

  # score a specific file without ingesting it
  python batch_runner.py --score-only logs/audit_today.json

  # use existing saved models (skip retraining)
  python batch_runner.py --ingest logs/today.json --use-saved-models

  # change baseline window
  python batch_runner.py --ingest logs/today.json --baseline-days 14

scheduling (cron example - run every hour)
---------
  0 * * * * /usr/bin/python3 /path/to/batch_runner.py --ingest /var/log/audit/*.json
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# add drift_detector package root to path
sys.path.insert(0, os.path.dirname(__file__))

from drift_detector.log_store  import LogStore
from pipeline   import DriftDetectionPipeline


# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------

DEFAULT_STORE_ROOT    = "./log_store"
DEFAULT_MODELS_DIR    = "./models"
DEFAULT_OUTPUT_DIR    = "./scored_output"
DEFAULT_BASELINE_DAYS = 7
DEFAULT_THRESHOLD     = 0.65
DEFAULT_CONTAMINATION = 0.02


# ---------------------------------------------------------------------------
# `BatchRunner`
# ---------------------------------------------------------------------------

class BatchRunner:
    """
    orchestrates log ingestion, model training, and scoring for batch runs.

    parameters
    ----------
    store_root      : path to the `LogStore` directory
    models_dir      : where to save/load fitted detector models
    output_dir      : where scored csv files are written
    baseline_days   : how many days of history to use as training baseline
    threshold       : anomaly score cutoff
    contamination   : expected anomaly fraction for isolation forest
    """

    def __init__(
        self,
        store_root:      str   = DEFAULT_STORE_ROOT,
        models_dir:      str   = DEFAULT_MODELS_DIR,
        output_dir:      str   = DEFAULT_OUTPUT_DIR,
        baseline_days:   int   = DEFAULT_BASELINE_DAYS,
        threshold:       float = DEFAULT_THRESHOLD,
        contamination:   float = DEFAULT_CONTAMINATION,
    ):
        self.store        = LogStore(store_root)
        self.models_dir   = models_dir
        self.output_dir   = output_dir
        self.baseline_days = baseline_days

        self.pipeline = DriftDetectionPipeline(
            threshold=threshold,
            contamination=contamination,
        )

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(models_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # main entry points
    # ------------------------------------------------------------------

    def run(
        self,
        ingest_paths:     list[str] | None = None,
        use_saved_models: bool             = False,
        score_only_path:  str | None       = None,
    ) -> pd.DataFrame:
        """
        full batch run.

        parameters
        ----------
        ingest_paths      : list of log file paths to ingest before scoring
        use_saved_models  : skip retraining; load previously saved models
        score_only_path   : score this file without ingesting it into the store

        returns
        -------
        scored `DataFrame` for the current batch
        """
        t0 = time.perf_counter()
        _banner("Batch Run", datetime.now(timezone.utc).isoformat())

        # 1. ingest new files
        if ingest_paths:
            for path in ingest_paths:
                for fpath in glob.glob(path):
                    print(f"\n[Batch] Ingesting {fpath} ...")
                    self.store.ingest(fpath)

        # 2. load baseline
        print(f"\n[Batch] Loading {self.baseline_days}-day baseline ...")
        baseline_df = self.store.get_baseline(days=self.baseline_days)

        if baseline_df.empty:
            print("[Batch] WARNING: No baseline data found. "
                  "Using transductive mode (scoring same data as training).")
            baseline_df = None

        # 3. load or train models
        if use_saved_models and _models_exist(self.models_dir):
            print(f"\n[Batch] Loading saved models from {self.models_dir} ...")
            self.pipeline.load_models(self.models_dir)
        elif baseline_df is not None:
            print("\n[Batch] Training detectors on baseline ...")
            self._fit_on_baseline(baseline_df)
            self.pipeline.save_models(self.models_dir)
        else:
            print("\n[Batch] Skipping separate training (no baseline yet).")

        # 4. get live data to score
        if score_only_path:
            print(f"\n[Batch] Loading score-only data: {score_only_path} ...")
            live_df = self.pipeline._load(score_only_path)
        else:
            print("\n[Batch] Loading today's events ...")
            live_df = self.store.get_today()

        if live_df.empty:
            print("[Batch] No live events to score. Exiting.")
            return pd.DataFrame()

        # 5. score
        print(f"\n[Batch] Scoring {len(live_df)} events ...")
        if baseline_df is not None and not use_saved_models:
            result = self.pipeline.run_incremental(baseline_df, live_df)
        else:
            result = self.pipeline.run(live_df)

        # 6. save output
        out_path = self._save_results(result)

        elapsed = time.perf_counter() - t0
        _banner(
            "Done",
            f"{len(result)} events scored in {elapsed:.1f}s  →  {out_path}"
        )
        self._print_top_anomalies(result)
        return result

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _fit_on_baseline(self, baseline_df: pd.DataFrame) -> None:
        """fit all detectors on the baseline `DataFrame`."""
        from features import build_all_features

        feats = build_all_features(baseline_df)
        detector_map = {
            "ueba":     feats["user"],
            "process":  feats["process"],
            "lateral":  feats["graph"],
            "temporal": feats["temporal"],
        }
        for name, detector in self.pipeline.detectors.items():
            print(f"  Fitting {name} ...")
            detector.fit(detector_map[name])

    def _save_results(self, result: pd.DataFrame) -> str:
        ts       = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.output_dir, f"scored_{ts}.csv")
        result.to_csv(out_path, index=False)
        print(f"\n[Batch] Results saved → {out_path}")
        return out_path

    def _print_top_anomalies(self, result: pd.DataFrame, n: int = 10) -> None:
        flagged = result[result["is_anomaly"]].sort_values(
            "anomaly_score", ascending=False
        ).head(n)

        if flagged.empty:
            print("\n[Batch] No events exceeded the anomaly threshold.")
            return

        display_cols = [c for c in [
            "timestamp", "event_id", "computer", "SubjectUserName",
            "NewProcessName", "CommandLine",
            "anomaly_score", "severity",
            "score_ueba", "score_process", "score_lateral", "score_temporal",
        ] if c in result.columns]

        print(f"\n[Batch] Top {len(flagged)} anomalous events:\n")
        print(flagged[display_cols].to_string(index=False, max_colwidth=60))

    def store_stats(self) -> None:
        """print a summary of what's in the log store."""
        stats = self.store.stats()
        if stats.empty:
            print("[Batch] Log store is empty.")
            return
        print(f"\n[LogStore] {self.store.store_size_mb()} MB total")
        print(stats.to_string(index=False))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _banner(title: str, detail: str = "") -> None:
    line = "─" * 60
    print(f"\n{line}")
    print(f"  {title}")
    if detail:
        print(f"  {detail}")
    print(line)


def _models_exist(models_dir: str) -> bool:
    return all(
        os.path.exists(os.path.join(models_dir, f"{name}.pkl"))
        for name in ["ueba", "process", "lateral", "temporal"]
    )


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch behavioral drift detection runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ingest", nargs="+", metavar="PATH",
        help="Log file(s) or glob pattern to ingest before scoring"
    )
    p.add_argument(
        "--score-only", metavar="PATH",
        help="Score this file without ingesting it into the store"
    )
    p.add_argument(
        "--use-saved-models", action="store_true",
        help="Skip retraining; load previously saved models"
    )
    p.add_argument("--store-root",      default=DEFAULT_STORE_ROOT)
    p.add_argument("--models-dir",      default=DEFAULT_MODELS_DIR)
    p.add_argument("--output-dir",      default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--baseline-days",   type=int,   default=DEFAULT_BASELINE_DAYS)
    p.add_argument("--threshold",       type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--contamination",   type=float, default=DEFAULT_CONTAMINATION)
    p.add_argument("--store-stats",     action="store_true",
                   help="Print log store statistics and exit")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    runner = BatchRunner(
        store_root     = args.store_root,
        models_dir     = args.models_dir,
        output_dir     = args.output_dir,
        baseline_days  = args.baseline_days,
        threshold      = args.threshold,
        contamination  = args.contamination,
    )

    if args.store_stats:
        runner.store_stats()
        sys.exit(0)

    runner.run(
        ingest_paths     = args.ingest,
        use_saved_models = args.use_saved_models,
        score_only_path  = args.score_only,
    )
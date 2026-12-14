"""
unified_engine.py
-----------------
orchestrates both models on their correct schedules:

  primary model  - runs every day
  ├── scores each incoming event in real time (ml + rule engine)
  ├── records daily canary scores (model health check)
  ├── records daily score distribution (for secondary to inspect)
  └── saves scoring output to csv

  secondary model - runs every sunday (once per week)
  ├── reads 7 days of canary ledger and score distribution ledger
  ├── runs four-test poison audit against the primary
  ├── if suspicious or poisoned  → freezes primary model learning
  ├── if poisoned               → rolls back primary to pre-attack snapshot
  └── if clean                  → takes a fresh weekly snapshot + unfreezes

the secondary model's role is not to detect threats in logs.
its role is to detect whether the primary model has been compromised.

data flow
---------

  monday-saturday (daily)
  ─────────────────────────────────────────────────────────────
  logs → [primary: `RealtimeScorer` + `RuleEngine`] → scored_events.csv
                    │
                    ├─ alerts.jsonl   (real-time threat alerts)
                    ├─ canary_ledger  (daily health snapshot)
                    └─ score_ledger   (daily score distribution)

  sunday (weekly)
  ─────────────────────────────────────────────────────────────
  canary_ledger + score_ledger + model buffer
     → [secondary: `PoisonDetector`]
           │
           ├─ poison_audit_log.jsonl   (weekly audit records)
           ├─ clean     → weekly snapshot + unfreeze if frozen
           ├─ watch     → alert, no action
           ├─ suspicious→ freeze primary
           └─ poisoned  → freeze + rollback primary

usage
-----
  # production - called from cron
  python unified_engine.py --daily  logs/2024-03-04.json
  python unified_engine.py --weekly

  # manual full run (primary + secondary together)
  python unified_engine.py --full  logs/today.json

  # check alerts
  python unified_engine.py --alerts --severity high

  # see audit history
  python unified_engine.py --audit-history

  # from python
  from unified_engine import `UnifiedEngine`
  engine = `UnifiedEngine()`
  engine.run_daily("logs/today.json")   # every day
  engine.run_weekly()                   # every sunday
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from primary.realtime_scorer  import RealtimeScorer
from primary.rule_engine       import RuleEngine
from primary.alert_generator   import AlertGenerator, Alert
from primary.model_health      import ModelHealth
from secondary.poison_detector import PoisonDetector


# ---------------------------------------------------------------------------
# `UnifiedEngine`
# ---------------------------------------------------------------------------

class UnifiedEngine:
    """
    single entry point for both daily and weekly detection workflows.

    parameters
    ----------
    health_dir      : where model snapshots and ledgers are stored
    alert_path      : path to the alert store (.jsonl)
    output_dir      : where daily scored csvs are written
    ml_threshold    : primary ml score above which to generate an alert
    rule_threshold  : rule score above which to generate an alert
    contamination   : if contamination fraction
    dedup_minutes   : alert deduplication window in minutes
    """

    def __init__(
        self,
        health_dir:    str   = "./primary_health",
        alert_path:    str   = "./alerts.jsonl",
        output_dir:    str   = "./scored_output",
        ml_threshold:  float = 0.65,
        rule_threshold: float = 0.55,
        contamination: float = 0.02,
        dedup_minutes: int   = 30,
    ):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir

        # ── primary model components ───────────────────────────────────
        self.scorer  = RealtimeScorer(contamination=contamination)
        self.rules   = RuleEngine()
        self.alerts  = AlertGenerator(
            alert_path           = alert_path,
            dedup_window_minutes = dedup_minutes,
            ml_threshold         = ml_threshold,
            rule_threshold       = rule_threshold,
        )

        # `ModelHealth` wraps the scorer, exposing it to the secondary
        self.health = ModelHealth(scorer=self.scorer, health_dir=health_dir)

        # ── secondary model component ──────────────────────────────────
        self.poison_detector = PoisonDetector(
            health            = self.health,
            audit_log_path    = str(Path(health_dir) / "poison_audit_log.jsonl"),
            ref_snapshot_path = str(Path(health_dir) / "reference_snapshot.pkl"),
        )

        # failed logins per source, for the burst rule
        self._failures: dict[str, deque] = {}
        self._quiet_until = 0.0

        # try to load a previously saved scorer state
        self._try_load_scorer(health_dir)

    # ------------------------------------------------------------------
    # daily workflow  (called every day)
    # ------------------------------------------------------------------

    def run_daily(
        self,
        log_source: str | pd.DataFrame,
        date:       str | None = None,
    ) -> dict:
        """
        full daily pipeline:
          1. parse logs
          2. score every event (primary ml + rule engine)
          3. generate and store alerts
          4. run daily health check (canary scores)
          5. record today's score distribution for secondary inspection
          6. save scored output to csv

        parameters
        ----------
        log_source : path to log file (.json/.evtx) or `DataFrame`
        date       : iso date string for the run (defaults to today)

        returns dict with scored_df, alerts, health_check
        """
        today = date or datetime.now(timezone.utc).date().isoformat()
        _banner(f"PRIMARY MODEL  -  Daily Run  {today}")

        # 1. load
        df = self._load(log_source)
        print(f"  Events: {len(df):,}  |  Date: {today}")

        if self.scorer._frozen:
            print(f"\n  ⚠  PRIMARY MODEL IS FROZEN - secondary audit flagged poisoning.")
            print(f"  Events will be SCORED but learning is SUSPENDED.")
            print(f"  Resolve the weekly audit before resuming normal operation.\n")

        # 2. score all events
        scored_df, day_alerts = self._score_dataframe(df)

        # 3. record score distribution for the secondary model to inspect weekly
        ml_scores = scored_df["primary_ml_score"].tolist()
        self.health.record_score_distribution(ml_scores, date=today)

        # 4. daily canary health check - records to canary_ledger
        health_check = self.health.daily_check()

        # 5. save output
        out_path = os.path.join(self.output_dir, f"scored_{today}.csv")
        scored_df.to_csv(out_path, index=False)
        print(f"\n  Output saved → {out_path}")

        # 6. persist scorer state so weekly audit can inspect it
        self._save_scorer(self.health.health_dir)

        self.alerts.print_summary()
        self._daily_summary(scored_df, day_alerts, health_check)

        return {
            "scored_df":    scored_df,
            "alerts":       day_alerts,
            "health_check": health_check,
            "output_path":  out_path,
        }

    # ------------------------------------------------------------------
    # weekly workflow  (called every sunday)
    # ------------------------------------------------------------------

    def run_weekly(self) -> dict:
        """
        weekly secondary model audit of the primary model's integrity.
          1. `PoisonDetector` reads 7-day canary + score ledgers
          2. inspects what the primary has been learning (buffer audit)
          3. compares current vs reference model sensitivity
          4. issues verdict: clean / watch / suspicious / poisoned
          5. takes action: freeze, rollback, snapshot, or unfreeze

        returns the `PoisonAuditResult` as a dict.
        """
        _banner("SECONDARY MODEL  -  Weekly Poison Audit")

        audit_result = self.poison_detector.run_weekly_audit()

        # generate a model-integrity alert if concerning
        if audit_result.verdict in ("WATCH", "SUSPICIOUS", "POISONED"):
            self._generate_integrity_alert(audit_result)

        return audit_result.to_dict()

    # ------------------------------------------------------------------
    # combined  (for testing / one-shot runs)
    # ------------------------------------------------------------------

    def run_full(
        self,
        log_source:     str | pd.DataFrame,
        also_run_weekly: bool = True,
    ) -> dict:
        """run daily pipeline then immediately run the weekly audit."""
        daily  = self.run_daily(log_source)
        weekly = self.run_weekly() if also_run_weekly else {}
        return {"daily": daily, "weekly": weekly}

    # ------------------------------------------------------------------
    # event-by-event scoring  (for api / streaming integration)
    # ------------------------------------------------------------------

    def process_event(self, event: dict) -> Alert | None:
        """score one event and return an alert if warranted."""
        rules = self.evaluate_rules(event)
        return self._raise(event, self.scorer.score_event(event, learn=self.harmless(rules)), rules)

    def evaluate_rules(self, event: dict) -> dict:
        """the rule engine, with the number of recent failures from the same source filled in."""
        return self.rules.evaluate({**event, "_recent_failures": self._count_failures(event)})

    def harmless(self, rules: dict) -> bool:
        """only events no rule objects to are learned, or attacks would slowly become normal."""
        return rules["rule_score"] < self.alerts.rule_threshold

    def _raise(self, event: dict, ml_result: dict, rules: dict) -> Alert | None:
        if time.monotonic() < self._quiet_until:
            return None
        return self.alerts.process_primary_result(event, ml_result, rules)

    def _count_failures(self, event: dict) -> int:
        if str(event.get("event_id")) not in ("4625", "4771"):
            return 0
        source = str(event.get("IpAddress") or event.get("SubjectUserName") or event.get("user") or "")
        at = RealtimeScorer._parse_ts(event.get("timestamp"))
        if not source or at is None:
            return 1
        if source not in self._failures and len(self._failures) >= 10_000:
            self._failures.pop(next(iter(self._failures)))  # the oldest source
        recent = self._failures.setdefault(source, deque(maxlen=50))
        recent.append(at.timestamp())
        return sum(1 for t in recent if 0 <= at.timestamp() - t <= 600)

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------

    def get_alerts(
        self,
        severity: str | None = None,
        entity:   str | None = None,
        last_n:   int        = 50,
    ) -> list[dict]:
        return self.alerts.load_alerts(
            severity=severity, entity=entity, last_n=last_n
        )

    def get_audit_history(self) -> list[dict]:
        return self.poison_detector.load_audit_history()

    def model_status(self) -> dict:
        return self.health.status_report()

    # ------------------------------------------------------------------
    # maintenance mode  (section 10 of spec)
    # ------------------------------------------------------------------

    def enable_maintenance_mode(self, duration_minutes: int = 60) -> None:
        """no alerts for a while, for planned work. events are still scored and learned."""
        self._quiet_until = time.monotonic() + duration_minutes * 60
        print(f"  [Engine] maintenance mode on for {duration_minutes} min.")

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _score_dataframe(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[Alert]]:
        ml_scores, rule_scores = [], []
        severities, is_anomaly = [], []
        novelties, techniques  = [], []
        fired_alerts: list[Alert] = []

        events = df.to_dict("records")
        rules = [self.evaluate_rules(event) for event in events]
        scores = self.scorer.score_many(events, [self.harmless(r) for r in rules])
        for event, ml_r, rule_r in zip(events, scores, rules):
            alert = self._raise(event, ml_r, rule_r)

            ml_scores.append(ml_r.get("anomaly_score", 0.0))
            rule_scores.append(rule_r.get("rule_score", 0.0))
            severities.append(ml_r.get("severity", "LOW"))
            is_anomaly.append(ml_r.get("is_anomaly", False))
            novelties.append("|".join(ml_r.get("novelty_flags", [])))
            techniques.append("|".join(rule_r.get("techniques", [])))

            if alert:
                fired_alerts.append(alert)
                _print_alert(alert)

        result = df.copy()
        result["primary_ml_score"]   = ml_scores
        result["primary_rule_score"] = rule_scores
        result["primary_severity"]   = severities
        result["primary_is_anomaly"] = is_anomaly
        result["primary_novelty"]    = novelties
        result["primary_techniques"] = techniques
        return result, fired_alerts

    def _generate_integrity_alert(self, audit) -> None:
        alert = Alert(
            source        = "SECONDARY_INTEGRITY",
            severity      = {"WATCH": "MEDIUM", "SUSPICIOUS": "HIGH",
                             "POISONED": "CRITICAL"}.get(audit.verdict, "MEDIUM"),
            entity_name   = "primary_model",
            entity_type   = "model",
            timestamp     = datetime.now(timezone.utc).isoformat(),
            final_score   = audit.poison_score,
            novelty_flags = audit.findings,
        )
        p = Path(self.alerts.alert_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps(alert.to_dict()) + "\n")

    def _save_scorer(self, health_dir) -> None:
        self.scorer.save(str(Path(health_dir) / "live_scorer.pkl"))

    def _try_load_scorer(self, health_dir: str) -> None:
        path = Path(health_dir) / "live_scorer.pkl"
        if path.exists():
            try:
                self.scorer = RealtimeScorer.load(str(path))
                self.health.scorer = self.scorer
                print(f"[Engine] Loaded saved primary model from {path}")
            except Exception as exc:
                print(f"[Engine] Saved model not usable, starting fresh: {exc}")

    @staticmethod
    def _load(source) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            return source.copy()
        from parse_logs import parse_log
        return parse_log(source)

    @staticmethod
    def _daily_summary(df: pd.DataFrame, alerts: list, health: dict) -> None:
        n       = len(df)
        flagged = int(df.get("primary_is_anomaly", pd.Series(False, index=df.index)).sum())
        sev_icon = {"HEALTHY": "✓", "WARNING": "▲",
                    "CRITICAL": "◆", "COMPROMISED": "🔴"}.get(
                    health.get("status", ""), "?")

        print(f"\n{'═'*55}")
        print(f"  DAILY SUMMARY")
        print(f"{'═'*55}")
        print(f"  Events processed  : {n:,}")
        print(f"  Flagged anomalies : {flagged:,}  ({flagged/max(n,1)*100:.1f}%)")
        print(f"  Alerts generated  : {len(alerts)}")
        print(f"  Canary health     : {sev_icon} {health.get('status','?')}  "
              f"(mean={health.get('mean_canary_score', 0):.3f})")
        sev_cnt = Counter(
            df.loc[df.get("primary_is_anomaly", pd.Series(False, index=df.index)),
                   "primary_severity"]
        )
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            if sev_cnt.get(sev, 0):
                print(f"  {sev:<10}       : {sev_cnt[sev]}")
        print(f"{'═'*55}\n")


# ---------------------------------------------------------------------------
# shared print helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    print(f"\n{'═'*55}")
    print(f"  {title}")
    print(f"{'═'*55}")


def _print_alert(alert: Alert) -> None:
    icons = {"LOW": "·", "MEDIUM": "▲", "HIGH": "◆", "CRITICAL": "🔴"}
    icon  = icons.get(alert.severity, "?")
    rules = [r["name"] for r in alert.fired_rules] if alert.fired_rules else []
    print(f"  {icon} [{alert.severity:<8}] [{alert.source:<18}]  "
          f"entity={alert.entity_name!r}  score={alert.final_score:.3f}"
          + (f"\n    rules={rules}" if rules else ""))


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified primary+secondary AI detection engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--daily",         metavar="LOG",
                      help="Run daily primary pipeline on this log file")
    mode.add_argument("--weekly",        action="store_true",
                      help="Run weekly secondary poison audit")
    mode.add_argument("--full",          metavar="LOG",
                      help="Run daily then weekly audit")
    mode.add_argument("--alerts",        action="store_true",
                      help="Print stored alerts and exit")
    mode.add_argument("--audit-history", action="store_true",
                      help="Print past weekly audit results")
    mode.add_argument("--status",        action="store_true",
                      help="Print primary model health status")

    p.add_argument("--severity",       default=None)
    p.add_argument("--entity",         default=None)
    p.add_argument("--health-dir",     default="./primary_health")
    p.add_argument("--alert-path",     default="./alerts.jsonl")
    p.add_argument("--output-dir",     default="./scored_output")
    p.add_argument("--ml-threshold",   type=float, default=0.65)
    p.add_argument("--rule-threshold", type=float, default=0.55)
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    engine = UnifiedEngine(
        health_dir     = args.health_dir,
        alert_path     = args.alert_path,
        output_dir     = args.output_dir,
        ml_threshold   = args.ml_threshold,
        rule_threshold = args.rule_threshold,
    )

    if args.alerts:
        for a in engine.get_alerts(severity=args.severity, entity=args.entity):
            print(json.dumps(a, indent=2))
    elif args.audit_history:
        for h in engine.get_audit_history():
            print(json.dumps(h, indent=2))
    elif args.status:
        print(json.dumps(engine.model_status(), indent=2))
    elif args.daily:
        engine.run_daily(args.daily)
    elif args.weekly:
        engine.run_weekly()
    elif args.full:
        engine.run_full(args.full)
    else:
        print("Specify a mode: --daily, --weekly, --full, "
              "--alerts, --audit-history, --status")
        sys.exit(1)

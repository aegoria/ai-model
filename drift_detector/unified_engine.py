"""
unified_engine.py
-----------------
the live model, the rules and the alert store in one place. analysis.py uses it for the service, and
this file runs it on log files, from cron or by hand:

    python unified_engine.py --daily logs/2026-12-01.json     score a log, learn from it, keep the alerts
    python unified_engine.py --weekly                         was the model tampered with?
    python unified_engine.py --full logs/today.json           both
    python unified_engine.py --alerts --severity high         the stored alerts, from this severity up
    python unified_engine.py --status
    python unified_engine.py --audit-history
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from primary.alert_generator import SEVERITIES, Alert, AlertGenerator
from primary.model_health import ModelHealth
from primary.realtime_scorer import RealtimeScorer
from primary.rule_engine import RuleEngine
from secondary.poison_detector import PoisonDetector

FAILED_LOGINS = ("4625", "4771")
BURST_SECONDS = 600
MAX_SOURCES = 10_000    # of failed logins. made up addresses must not fill the memory


class UnifiedEngine:
    """
    health_dir     : what the model learned, and how it was doing
    alert_path     : the alert store, one json object per line
    output_dir     : where `run_daily` puts the scored events
    ml_threshold   : the model alone raises an alert from this score on
    rule_threshold : a rule does from this one on, and events above it are never learned
    """

    def __init__(self, health_dir: str = "./primary_health", alert_path: str = "./alerts.jsonl",
                 output_dir: str = "./scored_output", ml_threshold: float = 0.65, rule_threshold: float = 0.55):
        self.output_dir = output_dir
        self.rules = RuleEngine()
        self.alerts = AlertGenerator(alert_path, ml_threshold=ml_threshold, rule_threshold=rule_threshold)
        self.health = ModelHealth(RealtimeScorer(), health_dir)
        self.health.when_blind = self.run_weekly
        self.poison_detector = PoisonDetector(self.health)
        self._failures: dict[str, deque] = {}   # when logins from a source failed, for the burst rule
        self._quiet_until = 0.0

    @property
    def scorer(self) -> RealtimeScorer:
        return self.health.scorer   # a rollback puts another one in its place

    # ------------------------------------------------------------------
    # files, from cron
    # ------------------------------------------------------------------

    def run_daily(self, source: str | pd.DataFrame, date: str | None = None) -> dict:
        """scores a log, learns from its harmless part and stores the alerts."""
        date = date or datetime.now(timezone.utc).date().isoformat()
        if isinstance(source, str):
            from parse_logs import parse_log
            source = parse_log(source)
        # a table fills the gaps in its rows with nan, which would be taken for a name or a command
        events = [{k: v for k, v in event.items() if v == v} for event in source.to_dict("records")]
        rules = [self.evaluate_rules(event) for event in events]
        scores = self.scorer.score_many(events, [self.harmless(r) for r in rules])
        alerts = [a for a in map(self._raise, events, scores, rules) if a]

        scored = source.assign(
            primary_ml_score=[s["anomaly_score"] for s in scores],
            primary_rule_score=[r["rule_score"] for r in rules],
            primary_severity=[s["severity"] for s in scores],
            primary_is_anomaly=[s["is_anomaly"] for s in scores],
            primary_novelty=["|".join(s["novelty_flags"]) for s in scores],
            primary_techniques=["|".join(r["techniques"]) for r in rules],
        )
        os.makedirs(self.output_dir, exist_ok=True)
        out = os.path.join(self.output_dir, f"scored_{date}.csv")
        scored.to_csv(out, index=False)

        self.health.record_scores([s["anomaly_score"] for s in scores], date)
        self.health.save()
        test = self.health.canary_days[-1] if self.health.canary_days else {"status": "LEARNING", "mean_canary_score": 0.0}
        for alert in alerts:
            print(f"  {alert.severity.lower():<8} {alert.final_score:.3f} {alert.entity_name}: {alert.reason}")
        print(f"{len(events)} events scored, {int(scored['primary_is_anomaly'].sum())} unusual, {len(alerts)} new alerts. "
              f"self test: {test['status'].lower()} ({test['mean_canary_score']:.2f}). scored events: {out}")
        return {"scored_df": scored, "alerts": alerts, "health_check": test, "output_path": out}

    def run_weekly(self) -> dict:
        """was the model tampered with? stops it and puts an older copy in its place if it was."""
        result = self.poison_detector.audit()
        # a freeze or a rollback that is not saved would be gone with this process
        self.health.save()
        if result["verdict"] != "CLEAN":
            self.alerts.store(Alert(
                source="SECONDARY_INTEGRITY", entity_name="primary_model", entity_type="model",
                severity="MEDIUM" if result["verdict"] == "WATCH" else "CRITICAL",
                timestamp=result["audited_at"], final_score=result["poison_score"], novelty_flags=result["findings"],
            ))
        print(f"audit of the model: {result['verdict'].lower()} ({result['poison_score']:.2f})")
        for line in result["findings"] + result["actions"]:
            print(f"  {line}")
        return result

    def run_full(self, source: str | pd.DataFrame) -> dict:
        return {"daily": self.run_daily(source), "weekly": self.run_weekly()}

    # ------------------------------------------------------------------
    # single events
    # ------------------------------------------------------------------

    def process_event(self, event: dict) -> Alert | None:
        """scores one event and learns from it, and returns an alert if it deserves one."""
        rules = self.evaluate_rules(event)
        return self._raise(event, self.scorer.score_event(event, learn=self.harmless(rules)), rules)

    def evaluate_rules(self, event: dict) -> dict:
        return self.rules.evaluate({**event, "_recent_failures": self._count_failures(event)})

    def harmless(self, rules: dict) -> bool:
        """only events no rule objects to are learned, or attacks would slowly become normal."""
        return rules["rule_score"] < self.alerts.rule_threshold

    def enable_maintenance_mode(self, duration_minutes: int = 60) -> None:
        """no alerts for a while, for planned work. events are still scored and learned."""
        self._quiet_until = time.monotonic() + duration_minutes * 60

    def _raise(self, event: dict, score: dict, rules: dict) -> Alert | None:
        return None if time.monotonic() < self._quiet_until else self.alerts.process(event, score, rules)

    def _count_failures(self, event: dict) -> int:
        """how many logins from the same source failed in the last ten minutes, with this one."""
        if str(event.get("event_id")) not in FAILED_LOGINS:
            return 0
        source = str(event.get("IpAddress") or event.get("SubjectUserName") or event.get("user") or "")
        at = RealtimeScorer._parse_ts(event.get("timestamp"))
        if not source or at is None:
            return 1
        if source not in self._failures and len(self._failures) >= MAX_SOURCES:
            self._failures.pop(next(iter(self._failures)))  # the oldest source
        recent = self._failures.setdefault(source, deque(maxlen=50))
        recent.append(at.timestamp())
        return sum(1 for t in recent if 0 <= at.timestamp() - t <= BURST_SECONDS)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")    # names in a log can hold letters a windows console does not have
    p = argparse.ArgumentParser(description="the live model on log files", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--daily", metavar="LOG", help="score a log file and learn from it")
    mode.add_argument("--weekly", action="store_true", help="check the model for tampering")
    mode.add_argument("--full", metavar="LOG", help="--daily and then --weekly")
    mode.add_argument("--alerts", action="store_true", help="print the stored alerts")
    mode.add_argument("--status", action="store_true", help="print how the model is doing")
    mode.add_argument("--audit-history", action="store_true", help="print the results of --weekly so far")
    p.add_argument("--severity", type=str.upper, choices=SEVERITIES, help="for --alerts, this severity and above")
    p.add_argument("--entity", help="for --alerts, one account or host")
    p.add_argument("--health-dir", default="./primary_health")
    p.add_argument("--alert-path", default="./alerts.jsonl")
    p.add_argument("--output-dir", default="./scored_output")
    p.add_argument("--ml-threshold", type=float, default=0.65)
    p.add_argument("--rule-threshold", type=float, default=0.55)
    args = p.parse_args()

    engine = UnifiedEngine(args.health_dir, args.alert_path, args.output_dir, args.ml_threshold, args.rule_threshold)
    if args.daily:
        engine.run_daily(args.daily)
    elif args.weekly:
        engine.run_weekly()
    elif args.full:
        engine.run_full(args.full)
    elif args.status:
        print(json.dumps(engine.health.status(), indent=2))
    else:
        found = engine.alerts.load(args.severity, args.entity) if args.alerts else engine.poison_detector.history()
        for entry in found:
            print(json.dumps(entry, indent=2))

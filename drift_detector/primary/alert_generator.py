"""
primary/alert_generator.py
--------------------------
creates, stores, deduplicates, and manages alerts from both the
primary (real-time) and secondary (long-term drift) models.

alert lifecycle
---------------
  open     → alert created, not yet acknowledged
  reviewed → analyst has seen it
  closed   → resolved or dismissed
  escalated→ elevated to higher severity by cross-model correlation

alert sources
-------------
  `PRIMARY_ML`      : per-event ml anomaly score exceeded threshold
  `PRIMARY_RULE`    : deterministic rule fired
  `SECONDARY_DRIFT` : long-term behavioral drift report
  correlated      : both primary + secondary fired on same entity

deduplication
-------------
  alerts are deduplicated within a configurable time window.
  two alerts are considered duplicates if:
    • same entity (user/host)
    • same technique or rule name
    • within dedup_window_minutes of each other

correlation (primary × secondary)
-----------------------------------
  when the primary model flags an entity and the secondary drift model
  has that entity at watch or above, the alert is automatically
  escalated and labeled as correlated - highest confidence signal.

storage
-------
  alerts are stored in a json-lines file (.jsonl) - one json object
  per line.  this allows streaming appends without loading the full file.
  the `AlertGenerator` can also emit alerts as python dicts for direct
  integration with a rest api response.
"""

from __future__ import annotations

import json
import hashlib
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# alert model
# ---------------------------------------------------------------------------

class Alert:
    """
    a single security alert with full context.

    fields
    ------
    alert_id        : unique uuid string
    source          : `PRIMARY_ML` / `PRIMARY_RULE` / `SECONDARY_DRIFT` / correlated
    severity        : low / medium / high / critical
    status          : open / reviewed / closed / escalated
    entity_name     : user or host the alert concerns
    entity_type     : 'user' / 'host'
    timestamp       : when the triggering event occurred
    detected_at     : when the alert was generated
    anomaly_score   : ml score [0-1] (none for pure-rule alerts)
    rule_score      : rule engine score [0-1] (none for pure-ml alerts)
    final_score     : combined score used for severity determination
    fired_rules     : list of rule dicts that triggered
    novelty_flags   : list of novelty signal strings
    techniques      : mitre att&ck technique ids
    tactics         : mitre att&ck tactic names
    drift_level     : secondary model drift level (if correlated)
    drift_drivers   : top drift contributing features (if correlated)
    raw_event       : snapshot of the triggering event dict
    recommended_actions : list of suggested response steps
    dedup_key       : hash used for deduplication
    """

    def __init__(
        self,
        source:        str,
        severity:      str,
        entity_name:   str,
        entity_type:   str,
        timestamp:     str,
        anomaly_score: float | None = None,
        rule_score:    float | None = None,
        final_score:   float        = 0.0,
        fired_rules:   list  = None,
        novelty_flags: list  = None,
        techniques:    list  = None,
        tactics:       list  = None,
        raw_event:     dict  = None,
        drift_level:   str | None = None,
        drift_drivers: list  = None,
    ):
        self.alert_id   = str(uuid.uuid4())
        self.source     = source
        self.severity   = severity
        self.status     = "OPEN"
        self.entity_name  = entity_name
        self.entity_type  = entity_type
        self.timestamp    = timestamp
        self.detected_at  = datetime.now(timezone.utc).isoformat()
        self.anomaly_score = anomaly_score
        self.rule_score    = rule_score
        self.final_score   = final_score
        self.fired_rules   = fired_rules   or []
        self.novelty_flags = novelty_flags or []
        self.techniques    = techniques    or []
        self.tactics       = tactics       or []
        self.raw_event     = raw_event     or {}
        self.drift_level   = drift_level
        self.drift_drivers = drift_drivers or []
        self.recommended_actions = self._build_recommendations()
        self.dedup_key = self._compute_dedup_key()

    def _compute_dedup_key(self) -> str:
        parts = [
            self.entity_name,
            ",".join(sorted(self.techniques)) or self.source,
            self.fired_rules[0]["name"] if self.fired_rules else "",
        ]
        return hashlib.md5("|".join(parts).encode()).hexdigest()

    def _build_recommendations(self) -> list[str]:
        recs = []
        techs = set(self.techniques)

        if "T1003" in techs or "T1003.001" in techs:
            recs += [
                "Isolate endpoint immediately",
                "Capture memory dump for forensic analysis",
                "Reset all credentials for affected accounts",
                "Review LSASS access audit logs",
            ]
        if "T1059.001" in techs:
            recs += [
                "Review PowerShell transcript logs",
                "Check for scheduled tasks created in the same window",
                "Enable PowerShell script block logging if not active",
            ]
        if "T1543.003" in techs:
            recs += [
                "Audit all modified services",
                "Check service binary paths for modification",
                "Review Event ID 7045 (new service installed)",
            ]
        if "T1070.001" in techs:
            recs += [
                "Audit log cleared - immediately capture remaining logs",
                "Check for lateral movement from this endpoint",
                "Review backup/shadow copy logs",
            ]
        if "T1566.001" in techs:
            recs += [
                "Quarantine the Office document if identifiable",
                "Scan all recent email attachments",
                "Block macro execution in Office Group Policy",
            ]
        if not recs:
            recs = [
                "Investigate the flagged event in context",
                "Review recent activity for the affected entity",
                "Consider escalating if pattern continues",
            ]
        return recs

    def to_dict(self) -> dict:
        return {
            "alert_id":           self.alert_id,
            "source":             self.source,
            "severity":           self.severity,
            "status":             self.status,
            "entity_name":        self.entity_name,
            "entity_type":        self.entity_type,
            "timestamp":          self.timestamp,
            "detected_at":        self.detected_at,
            "anomaly_score":      self.anomaly_score,
            "rule_score":         self.rule_score,
            "final_score":        round(self.final_score, 4),
            "fired_rules":        self.fired_rules,
            "novelty_flags":      self.novelty_flags,
            "techniques":         self.techniques,
            "tactics":            self.tactics,
            "drift_level":        self.drift_level,
            "drift_drivers":      self.drift_drivers,
            "recommended_actions": self.recommended_actions,
            "dedup_key":          self.dedup_key,
        }

    def __repr__(self) -> str:
        return (f"<Alert [{self.severity}] {self.source} "
                f"entity={self.entity_name!r} score={self.final_score:.3f}>")


# ---------------------------------------------------------------------------
# `AlertGenerator`
# ---------------------------------------------------------------------------

class AlertGenerator:
    """
    creates and manages alerts from primary ml + rule + secondary drift signals.

    parameters
    ----------
    alert_path          : path to .jsonl file for persistent alert storage
    dedup_window_minutes: suppress duplicate alerts within this window
    ml_threshold        : primary ml score at which to generate an alert
    rule_threshold      : rule score at which to generate a rule alert
    """

    def __init__(
        self,
        alert_path:           str   = "./alerts.jsonl",
        dedup_window_minutes: int   = 30,
        ml_threshold:         float = 0.65,
        rule_threshold:       float = 0.55,
    ):
        self.alert_path    = Path(alert_path)
        self.dedup_window  = timedelta(minutes=dedup_window_minutes)
        self.ml_threshold  = ml_threshold
        self.rule_threshold = rule_threshold
        self._alert_path_str = str(alert_path)

        # in-memory dedup cache: dedup_key → last_detected_at datetime
        self._dedup_cache: dict[str, datetime] = {}

        # in-memory secondary drift state for cross-model correlation
        # entity_name → latest `DriftReport`
        self._drift_state: dict[str, Any] = {}

        # alert counters for this session
        self._counts = {"total": 0, "deduped": 0, "correlated": 0}

    # ------------------------------------------------------------------
    # primary model alert creation
    # ------------------------------------------------------------------

    def process_primary_result(
        self,
        event:        dict,
        ml_result:    dict,   # output of `RealtimeScorer.score_event()`
        rule_result:  dict,   # output of `RuleEngine.evaluate()`
    ) -> Alert | None:
        """
        decide whether to generate an alert from primary model outputs.

        returns an alert or none (if below threshold or deduplicated).
        """
        ml_score   = ml_result.get("anomaly_score", 0.0)
        rule_score = rule_result.get("rule_score", 0.0)
        fired      = rule_result.get("fired_rules", [])

        # determine if we should alert
        ml_fires   = ml_score   >= self.ml_threshold
        rule_fires = rule_score >= self.rule_threshold

        if not ml_fires and not rule_fires:
            return None

        # determine source
        if ml_fires and rule_fires:
            source = "PRIMARY_ML+RULE"
        elif rule_fires:
            source = "PRIMARY_RULE"
        else:
            source = "PRIMARY_ML"

        # combined final score - take max, boosted if both fire
        final = max(ml_score, rule_score)
        if ml_fires and rule_fires:
            final = min(final * 1.10, 1.0)   # 10% boost for double confirmation

        entity_name = str(event.get("SubjectUserName",
                          event.get("user", event.get("computer", "UNKNOWN"))) or "UNKNOWN")
        entity_type = "user" if event.get("SubjectUserName") or event.get("user") else "host"

        alert = Alert(
            source        = source,
            severity      = self._severity(ml_result if ml_fires else {}, rule_result if rule_fires else {}),
            entity_name   = entity_name,
            entity_type   = entity_type,
            timestamp     = str(event.get("timestamp", "")),
            anomaly_score = ml_score if ml_fires else None,
            rule_score    = rule_score if rule_fires else None,
            final_score   = final,
            fired_rules   = fired,
            novelty_flags = ml_result.get("novelty_flags", []),
            techniques    = rule_result.get("techniques", []),
            tactics       = rule_result.get("tactics", []),
            raw_event     = {k: v for k, v in event.items()
                             if k not in ("Message",)},  # strip verbose fields
        )

        # cross-model correlation: check secondary drift state
        alert = self._correlate_with_secondary(alert, entity_name)

        # deduplication
        if self._is_duplicate(alert):
            self._counts["deduped"] += 1
            return None

        self._store(alert)
        self._counts["total"] += 1
        return alert

    @staticmethod
    def _severity(ml_result: dict, rule_result: dict) -> str:
        """the louder of the two. a rule that knows mimikatz outranks a model that is unsure."""
        order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        votes = [ml_result.get("severity"), rule_result.get("highest_severity")]
        return max((v for v in votes if v in order), key=order.index, default="MEDIUM")

    # ------------------------------------------------------------------
    # secondary model alert creation
    # ------------------------------------------------------------------

    def process_drift_report(self, report: Any) -> Alert | None:
        """
        create an alert from a secondary model `DriftReport`.
        also updates the drift state cache for cross-model correlation.

        parameters
        ----------
        report : `DriftReport` object (from drift_comparator.py)
        """
        from drift_comparator import DRIFT_WATCH

        # always update state cache for correlation
        self._drift_state[report.entity_name] = report

        # only alert if meaningfully drifting
        if report.drift_score < DRIFT_WATCH:
            return None

        severity = {
            "STABLE":   "LOW",
            "WATCH":    "MEDIUM",
            "DRIFTING": "HIGH",
            "CRITICAL": "CRITICAL",
        }.get(report.drift_level, "MEDIUM")

        alert = Alert(
            source        = "SECONDARY_DRIFT",
            severity      = severity,
            entity_name   = report.entity_name,
            entity_type   = report.entity_type,
            timestamp     = report.window_end,
            anomaly_score = None,
            rule_score    = None,
            final_score   = report.drift_score,
            fired_rules   = [],
            novelty_flags = report.alerts,
            techniques    = [],
            tactics       = [],
            drift_level   = report.drift_level,
            drift_drivers = report.contributing[:5],
        )

        if self._is_duplicate(alert):
            self._counts["deduped"] += 1
            return None

        self._store(alert)
        self._counts["total"] += 1
        return alert

    # ------------------------------------------------------------------
    # cross-model correlation
    # ------------------------------------------------------------------

    def _correlate_with_secondary(self, alert: Alert, entity_name: str) -> Alert:
        """
        if the secondary model has this entity at watch or above,
        escalate the alert source and severity.
        """
        drift_report = self._drift_state.get(entity_name)
        if drift_report is None:
            return alert

        drift_level = getattr(drift_report, "drift_level", "STABLE")
        if drift_level in ("WATCH", "DRIFTING", "CRITICAL"):
            alert.source      = "CORRELATED"
            alert.drift_level = drift_level
            alert.drift_drivers = getattr(drift_report, "contributing", [])[:3]
            # escalate severity by one level
            sev_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            idx = sev_order.index(alert.severity)
            alert.severity = sev_order[min(idx + 1, 3)]
            alert.final_score = min(alert.final_score * 1.15, 1.0)
            self._counts["correlated"] += 1

        return alert

    # ------------------------------------------------------------------
    # storage
    # ------------------------------------------------------------------

    def _store(self, alert: Alert) -> None:
        self._dedup_cache[alert.dedup_key] = self._when(alert)
        self.alert_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.alert_path, "a") as f:
            f.write(json.dumps(alert.to_dict()) + "\n")

    def _is_duplicate(self, alert: Alert) -> bool:
        last = self._dedup_cache.get(alert.dedup_key)
        if last is None:
            return False
        return abs(self._when(alert) - last) < self.dedup_window

    @staticmethod
    def _when(alert: Alert) -> datetime:
        """the time of the event, not of the run: a replayed log has hours between its events."""
        try:
            at = datetime.fromisoformat(alert.timestamp.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------

    def load_alerts(
        self,
        severity:  str | None = None,
        status:    str | None = None,
        entity:    str | None = None,
        last_n:    int | None = None,
    ) -> list[dict]:
        """
        load and optionally filter alerts from the persistent store.

        parameters
        ----------
        severity : filter to this severity level (or above if prefixed with +)
        status   : filter to this status (open / reviewed / closed)
        entity   : filter to this entity_name
        last_n   : return only the last n alerts
        """
        if not self.alert_path.exists():
            return []

        alerts = []
        with open(self.alert_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    alerts.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        sev_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

        if severity:
            min_sev = sev_order.get(severity.lstrip("+"), 0)
            alerts = [a for a in alerts
                      if sev_order.get(a.get("severity", "LOW"), 0) >= min_sev]
        if status:
            alerts = [a for a in alerts if a.get("status") == status]
        if entity:
            alerts = [a for a in alerts if a.get("entity_name") == entity]
        if last_n:
            alerts = alerts[-last_n:]

        return alerts

    def summary(self) -> dict:
        """session statistics."""
        return {
            "total_alerts":       self._counts["total"],
            "deduped_suppressed": self._counts["deduped"],
            "correlated":         self._counts["correlated"],
            "drift_entities":     len(self._drift_state),
        }

    def print_summary(self) -> None:
        s = self.summary()
        print(f"\n  Alert Summary")
        print(f"  {'─'*35}")
        print(f"  Generated  : {s['total_alerts']}")
        print(f"  Suppressed : {s['deduped_suppressed']}  (dedup)")
        print(f"  Correlated : {s['correlated']}  (primary+secondary)")
        print(f"  Drift watch: {s['drift_entities']} entities")
        print(f"  {'─'*35}\n")

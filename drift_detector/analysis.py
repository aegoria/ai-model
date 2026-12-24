"""
analysis.py
-----------
the second opinion on a rust engine report.

the engine knows patterns: it says what happened. the models know what is normal here: they say how
unusual it was. this module puts the two together.

  - every finding of the engine becomes one alert, backed up or not by the model's view of the
    events behind it
  - events the model finds strange although no rule matched become alerts of their own
  - each incident gets a score, and the reasons its events stood out

results are kept per event, so a live report that grows by ten events costs ten events, and sending
the same report twice gives the same answer and teaches the model nothing new.
"""

from __future__ import annotations

import collections
import json
import threading
import time
import uuid
from datetime import datetime, timezone

from rust_adapter import convert_event, timeline_events
from unified_engine import UnifiedEngine

MODEL_VERSION = "2.0.0"
# normal traffic scores around 0.1, so this is already far out. raising an alert on the model's word
# alone takes more (`ml_threshold`), backing up a rule does not
AGREES_AT = 0.5
MAX_REMEMBERED = 60_000     # events whose result is kept
MAX_RULE_ALERTS = 1_000     # alerts from this repo's rules, per report. the dashboard takes 5,000 in all,
MAX_UNUSUAL_ALERTS = 100    # and the engine sends at most 2,000 findings. this many from the model alone
SAVE_EVERY_SECONDS = 30

NAMESPACE = uuid.UUID("5f0c3a52-9d0e-4a53-8f5e-0d6c1f1b7a10")

# how sure a finding of each severity makes us, before the model has its say
BASE_SCORE = {"critical": 0.92, "high": 0.78, "medium": 0.58, "low": 0.35, "info": 0.1}
SEVERITIES = ["info", "low", "medium", "high", "critical"]

# what a rule or a tactic means for the overall verdict
RULE_CLASS = {
    "login_after_brute_force": "credential_compromise",
    "login_from_listed_address": "valid_account_abuse",
    "brute_force": "brute_force_attack",
    "slow_brute_force": "brute_force_attack",
    "password_spraying": "brute_force_attack",
    "reverse_shell": "command_and_control",
}
TACTIC_CLASS = {
    "reconnaissance": "reconnaissance",
    "discovery": "reconnaissance",
    "initial access": "credential_compromise",
    "execution": "malicious_execution",
    "persistence": "persistence_mechanism",
    "privilege escalation": "privilege_escalation",
    # att&ck 20 split defense evasion in two. the old name stays for reports made before
    "stealth": "defense_evasion",
    "defense impairment": "defense_evasion",
    "defense evasion": "defense_evasion",
    "credential access": "credential_compromise",
    "lateral movement": "valid_account_abuse",
    "command and control": "command_and_control",
}


def _classify(rule: str | None, tactic: str | None) -> str:
    return RULE_CLASS.get(rule or "") or TACTIC_CLASS.get(str(tactic or "").lower(), "suspicious_activity")


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _objects(value) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


class Analyst:
    """one engine, used by one request at a time: the models are not safe to update in parallel."""

    def __init__(self, engine: UnifiedEngine):
        self.engine = engine
        self._lock = threading.Lock()
        self._results: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._unsaved = 0
        self._saved_at = time.monotonic()

    # ------------------------------------------------------------------
    # the analysis
    # ------------------------------------------------------------------

    def analyze(self, report: dict, learn: bool = True) -> dict:
        """learn=False for logs from somewhere else, which say nothing about what is normal here."""
        with self._lock:
            events = timeline_events(report)
            findings = _objects(report.get("findings"))
            judged = self._judge(events, findings, learn)

            covered: set[str] = set()
            alerts = []
            for finding in findings:
                alerts.append(self._alert_from_finding(finding, judged))
                covered.update(map(str, finding.get("event_ids") or []))
            alerts += self._alerts_from_rules(judged, covered)
            alerts += self._alerts_from_model(judged, covered)
            alerts.sort(key=lambda a: (-SEVERITIES.index(a["severity"].lower()), -a["final_score"], a["timestamp"]))

            incidents = [self._judge_incident(i, alerts, judged) for i in _objects(report.get("incidents"))]
            result = self._verdict(report, alerts, incidents, judged)
            self._maybe_save()
            return result

    def _judge(self, events: list[dict], findings: list[dict], learning: bool = True) -> dict[str, dict]:
        """a result per event, in order. new events are scored, known ones are looked up."""
        # an attack must not become part of what the model thinks is normal
        suspicious = {
            str(i) for f in findings if f.get("severity") in ("medium", "high", "critical")
            for i in f.get("event_ids") or []
        }
        keys = [str(e.get("id") or uuid.uuid5(NAMESPACE, json.dumps(e, sort_keys=True, default=str))) for e in events]
        fresh = {key: event for key, event in zip(keys, events) if key not in self._results}

        converted = [convert_event(e) for e in fresh.values()]
        rules = [self.engine.evaluate_rules(e) for e in converted]
        learn = [
            learning and key not in suspicious and self.engine.harmless(rule)
            for key, rule in zip(fresh, rules)
        ]
        scores = self.engine.scorer.score_many(converted, learn)
        if self.engine.scorer.ready and any(s["warming_up"] for s in scores):
            # the first events came before the model knew anything. now it can judge them too
            early = [i for i, s in enumerate(scores) if s["warming_up"]]
            for i, again in zip(early, self.engine.scorer.score_many([converted[i] for i in early], [False] * len(early))):
                scores[i] = again
        for (key, event), model_view, score, rule in zip(fresh.items(), converted, scores, rules):
            self._results[key] = {"id": key, "event": event, "converted": model_view, "ml": score, "rules": rule}
        self._unsaved += sum(learn)

        judged = {key: self._results[key] for key in keys}
        for key in judged:
            self._results.move_to_end(key)
        while len(self._results) > MAX_REMEMBERED:
            self._results.popitem(last=False)
        return judged

    # ------------------------------------------------------------------
    # alerts
    # ------------------------------------------------------------------

    def _alert_from_finding(self, finding: dict, judged: dict[str, dict]) -> dict:
        evidence = [judged[str(i)] for i in finding.get("event_ids") or [] if str(i) in judged]
        severity = str(finding.get("severity") or "medium").lower()
        severity = severity if severity in SEVERITIES else "medium"
        users, hosts = finding.get("users") or [], finding.get("hosts") or []
        return self._alert(
            key=f"finding:{finding.get('id')}",
            source="ENGINE",
            severity=severity,
            title=finding.get("title") or finding.get("rule") or "finding",
            description=finding.get("description") or "",
            rule=finding.get("rule"),
            technique=finding.get("technique"),
            tactic=finding.get("tactic"),
            evidence=evidence,
            base=BASE_SCORE[severity],
            user=users[0] if len(users) == 1 else None,
            host=hosts[0] if hosts else None,
            timestamp=finding.get("first_seen"),
            source_ip=finding.get("source_ip"),
            actions=[finding["recommendation"]] if finding.get("recommendation") else [],
            finding_id=finding.get("id"),
        )

    def _alerts_from_rules(self, judged: dict[str, dict], covered: set[str]) -> list[dict]:
        """this repo's own rules, mostly for windows, on events the engine had nothing to say about."""
        groups: dict[tuple, list[dict]] = {}
        for item in judged.values():
            if item["id"] in covered or item["rules"]["rule_score"] < self.engine.alerts.rule_threshold:
                continue
            rule = max(item["rules"]["fired_rules"], key=lambda r: r["score_floor"])
            event = item["converted"]
            groups.setdefault((rule["name"], event["SubjectUserName"], event["computer"]), []).append(item)
        alerts = []
        for (name, user, host), evidence in groups.items():
            rule = next(r for r in evidence[0]["rules"]["fired_rules"] if r["name"] == name)
            covered.update(item["id"] for item in evidence)
            alerts.append(self._alert(
                key=f"rule:{name}:{evidence[0]['id']}", source="RULE", severity=rule["severity"].lower(),
                title=name, description=rule["description"], rule=name, technique=rule["technique"],
                tactic=rule["tactic"].lower(), evidence=evidence, base=rule["score_floor"], user=user, host=host,
                timestamp=evidence[0]["event"].get("timestamp"), source_ip=evidence[0]["event"].get("source_ip"),
                actions=["check the event with the account owner"],
            ))
        alerts.sort(key=lambda a: -a["final_score"])
        return alerts[:MAX_RULE_ALERTS]

    def _alerts_from_model(self, judged: dict[str, dict], covered: set[str]) -> list[dict]:
        """strange events no rule matched. these are the ones nobody thought of beforehand."""
        groups: dict[tuple, list[dict]] = {}
        for item in judged.values():
            if item["id"] in covered or item["ml"]["anomaly_score"] < self.engine.alerts.ml_threshold:
                continue
            reasons = item["ml"]["reasons"]
            event = item["converted"]
            key = (event["SubjectUserName"], event["computer"], reasons[0]["feature"] if reasons else "")
            groups.setdefault(key, []).append(item)
        alerts = []
        for (user, host, reason), evidence in groups.items():
            worst = max(evidence, key=lambda i: i["ml"]["anomaly_score"])
            alerts.append(self._alert(
                key=f"model:{evidence[0]['id']}", source="MODEL", severity=worst["ml"]["severity"].lower(),
                title=f"unusual activity by {user} on {host}",
                description=f"no rule matched, but this is not normal here. most unusual event: {worst['event'].get('description')}",
                rule=None, technique=None, tactic=None, evidence=evidence, base=0.0, user=user, host=host,
                timestamp=evidence[0]["event"].get("timestamp"), source_ip=worst["event"].get("source_ip"),
                actions=["check whether this was planned work, and if it was not, what the account did next"],
            ))
        alerts.sort(key=lambda a: -a["final_score"])
        return alerts[:MAX_UNUSUAL_ALERTS]

    def _alert(self, *, key, source, severity, title, description, rule, technique, tactic, evidence, base,
               user, host, timestamp, source_ip, actions, finding_id=None) -> dict:
        unusual = [i for i in evidence if i["ml"]["anomaly_score"] >= AGREES_AT]
        ml = max((i["ml"]["anomaly_score"] for i in evidence), default=0.0)
        # agreement closes up to half of the remaining doubt, disagreement never lowers a finding
        final = 1 - (1 - base) * (1 - (ml if base == 0 else ml / 2))
        reasons = _merge_reasons(i["ml"]["reasons"] for i in (unusual or evidence))
        return {
            "alert_id": str(uuid.uuid5(NAMESPACE, key)),
            "source": source,
            "severity": severity.upper(),
            "title": title,
            "description": description,
            "classification": _classify(rule, tactic) if source != "MODEL" else "unusual_behaviour",
            "entity_name": user or host or "unknown",
            "entity_type": "user" if user else "host",
            "host": host,
            "username": user,
            "source_ip": source_ip,
            "timestamp": timestamp or "",
            "detected_at": datetime.now(timezone.utc).isoformat(),
            "anomaly_score": round(ml, 4),
            "rule_score": round(base, 4),
            "final_score": round(final, 4),
            "model_agrees": bool(unusual),
            "reasons": reasons,
            "fired_rules": [{"name": title, "rule": rule, "description": description, "technique": technique}] if rule else [],
            "techniques": [technique] if technique else [],
            "tactics": [tactic] if tactic else [],
            "recommended_actions": actions,
            "finding_id": finding_id,
            "event_ids": [i["id"] for i in evidence][:50],
            "event_count": len(evidence),
        }

    # ------------------------------------------------------------------
    # the bigger picture
    # ------------------------------------------------------------------

    def _judge_incident(self, incident: dict, alerts: list[dict], judged: dict[str, dict]) -> dict:
        ids = set(map(str, incident.get("finding_ids") or []))
        members = [a for a in alerts if a["finding_id"] in ids]
        # a dict and not a set: equally strong reasons keep the same order on every run
        events = dict.fromkeys(i for a in members for i in a["event_ids"] if i in judged)
        unusual = [i for i in events if judged[i]["ml"]["anomaly_score"] >= AGREES_AT]
        return {
            "incident_id": incident.get("id"),
            "ai_score": max((a["final_score"] for a in members), default=0.0),
            "model_agrees": bool(unusual),
            "events_checked": len(events),
            "unusual_events": len(unusual),
            "reasons": _merge_reasons(judged[i]["ml"]["reasons"] for i in (unusual or events)),
        }

    def _verdict(self, report: dict, alerts: list[dict], incidents: list[dict], judged: dict[str, dict]) -> dict:
        ready = self.engine.scorer.ready
        worst = alerts[0] if alerts else None
        if worst:
            score = max(a["final_score"] for a in alerts)
            classification = worst["classification"]
            # both sides agree: sure. only a rule, or only the model: less so
            confidence = 0.95 if worst["model_agrees"] and worst["rule_score"] else 0.75 if worst["rule_score"] else 0.5
        else:
            score = max((i["ml"]["anomaly_score"] for i in judged.values()), default=0.0)
            classification = "benign"
            confidence = 0.9 if ready and judged else 0.5 if judged else 0.0
        vectors = collections.Counter(a["classification"] for a in alerts)
        return {
            "ai_threat_score": round(score, 4),
            "ai_threat_classification": classification,
            "detected_attack_type": classification,
            "confidence_score": confidence,
            "primary_mitre_technique": next((a["techniques"][0] for a in alerts if a["techniques"]), None),
            "top_attack_vectors": [name for name, _ in vectors.most_common(10)],
            "explanation": self._explain(report, alerts, judged),
            "alerts": alerts,
            "incidents": incidents,
            "events_analyzed": len(judged),
            "model_version": MODEL_VERSION,
            "model_status": self.status(),
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _explain(self, report: dict, alerts: list[dict], judged: dict[str, dict]) -> str:
        if not judged and not alerts:
            return "no events to analyze, the system appears idle."
        incidents = _objects(report.get("incidents"))
        parts = [f"{_plural(len(judged), 'event')} checked."]
        if incidents:
            parts.append(f"{_plural(len(incidents), 'incident')} found, the most serious is: {incidents[0].get('title')}.")
        elif not alerts:
            parts.append("nothing suspicious was found.")
        if not self.engine.scorer.ready:
            parts.append("the model is still learning what is normal here, so this rests on rules alone.")
            return " ".join(parts)
        matched = [a for a in alerts if a["rule_score"]]
        if matched:
            agreed = sum(a["model_agrees"] for a in matched)
            parts.append(f"the model independently found {agreed} of {_plural(len(matched), 'rule based alert')} unusual.")
        alone = sum(1 for a in alerts if a["source"] == "MODEL")
        if alone:
            parts.append(f"it also raised {_plural(alone, 'alert')} that no rule covers.")
        return " ".join(parts)

    # ------------------------------------------------------------------
    # model upkeep
    # ------------------------------------------------------------------

    def status(self) -> dict:
        return {**self.engine.model_status(), "model_version": MODEL_VERSION}

    def audit(self) -> dict:
        """check the model for tampering now, instead of waiting for the weekly run."""
        with self._lock:
            self.engine.health.daily_check()
            result = self.engine.run_weekly()
            self.save()
            return result

    def _maybe_save(self) -> None:
        # the first time the model can judge anything, its self test should not wait
        if self._untested() or (self._unsaved and time.monotonic() - self._saved_at >= SAVE_EVERY_SECONDS):
            self.save()

    def _untested(self) -> bool:
        today = datetime.now(timezone.utc).date().isoformat()
        ledger = self.engine.health.get_canary_ledger(1)
        return self.engine.scorer.ready and not any(e.get("date") == today for e in ledger)

    def save(self) -> None:
        if self._untested():
            self.engine.health.daily_check()
        self.engine.health.save()
        self._unsaved, self._saved_at = 0, time.monotonic()


def _merge_reasons(lists, limit: int = 4) -> list[dict]:
    """the strongest reasons over several events, one entry per feature."""
    best: dict[str, dict] = {}
    for reason in (r for reasons in lists for r in reasons):
        known = best.get(reason["feature"])
        if known is None or reason["deviation"] > known["deviation"]:
            best[reason["feature"]] = reason
    return sorted(best.values(), key=lambda r: -r["deviation"])[:limit]

"""
primary/alert_generator.py
--------------------------
decides when an event becomes an alert, and keeps the alerts in a file with one json object per line.

the model has to be fairly sure before it raises one alone. a rule needs less. when both agree the
alert counts a little more. the same thing about the same account within half an hour is one alert.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from storage import append_line, read_lines

SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# what to do first, by att&ck technique
ADVICE = {
    "T1003": ["isolate the machine", "take a memory image before anything is restarted",
              "reset the passwords of every account that was signed in", "look at who read lsass in the audit log"],
    "T1059.001": ["read the powershell transcripts", "look for scheduled tasks created around the same time",
                  "turn on script block logging if it is off"],
    "T1543.003": ["list the services that changed", "check where their binary paths point",
                  "look for new services, event id 7045"],
    "T1070.001": ["save the logs that are left right away", "look for logins from this machine to others",
                  "compare with backups or a central copy of the logs"],
    "T1566.001": ["find the document and set it aside", "scan the attachments of recent mail",
                  "block office macros by group policy"],
}
ADVICE["T1003.001"] = ADVICE["T1003"]
GENERAL_ADVICE = ["look at what else the account did around that time", "ask its owner whether this was them"]


@dataclass
class Alert:
    source: str                 # PRIMARY_ML, PRIMARY_RULE, both with a +, or SECONDARY_INTEGRITY
    severity: str
    entity_name: str
    entity_type: str            # user, host or model
    timestamp: str              # of the event
    final_score: float
    anomaly_score: float | None = None
    rule_score: float | None = None
    fired_rules: list[dict] = field(default_factory=list)
    novelty_flags: list[str] = field(default_factory=list)
    techniques: list[str] = field(default_factory=list)
    tactics: list[str] = field(default_factory=list)
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    detected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def reason(self) -> str:
        return ", ".join(r["name"] for r in self.fired_rules) or ", ".join(self.novelty_flags) or "unusual for this system"

    @property
    def dedup_key(self) -> str:
        parts = self.entity_name, ",".join(sorted(self.techniques)) or self.source, self.fired_rules[0]["name"] if self.fired_rules else ""
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    @property
    def at(self) -> datetime:
        """the time of the event, not of the run: a replayed log has hours between its events."""
        try:
            at = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)

    def to_dict(self) -> dict:
        advice = [step for t in self.techniques for step in ADVICE.get(t, [])]
        return {**asdict(self), "recommended_actions": list(dict.fromkeys(advice)) or GENERAL_ADVICE}


class AlertGenerator:
    def __init__(self, path: str = "./alerts.jsonl", ml_threshold: float = 0.65, rule_threshold: float = 0.55,
                 quiet_minutes: int = 30):
        self.path = Path(path)
        self.ml_threshold, self.rule_threshold = ml_threshold, rule_threshold
        self._quiet = timedelta(minutes=quiet_minutes)
        self._last: dict[str, datetime] = {}

    def process(self, event: dict, score: dict, rules: dict) -> Alert | None:
        """an alert from what `RealtimeScorer` and `RuleEngine` say, None when neither objects or it is a repeat."""
        strange = score["anomaly_score"] >= self.ml_threshold
        forbidden = rules["rule_score"] >= self.rule_threshold
        if not strange and not forbidden:
            return None
        final = max(score["anomaly_score"], rules["rule_score"])
        votes = [score["severity"]] * strange + [rules["highest_severity"]] * forbidden
        user = event.get("SubjectUserName") or event.get("user")
        alert = Alert(
            source="PRIMARY_ML+RULE" if strange and forbidden else "PRIMARY_RULE" if forbidden else "PRIMARY_ML",
            # the louder of the two. a rule that knows mimikatz outranks a model that is unsure
            severity=max(votes, key=SEVERITIES.index),
            entity_name=str(user or event.get("computer") or "UNKNOWN"),
            entity_type="user" if user else "host",
            timestamp=str(event.get("timestamp") or ""),
            final_score=round(min(final * 1.1, 1.0) if strange and forbidden else final, 4),
            anomaly_score=score["anomaly_score"] if strange else None,
            rule_score=rules["rule_score"] if forbidden else None,
            fired_rules=rules["fired_rules"], novelty_flags=score["novelty_flags"],
            techniques=rules["techniques"], tactics=rules["tactics"],
        )
        last = self._last.get(alert.dedup_key)
        if last and abs(alert.at - last) < self._quiet:
            return None
        self._last[alert.dedup_key] = alert.at
        self.store(alert)
        return alert

    def store(self, alert: Alert) -> None:
        append_line(self.path, alert.to_dict())

    def load(self, severity: str | None = None, entity: str | None = None) -> list[dict]:
        """the stored alerts, from this severity up."""
        return [
            a for a in read_lines(self.path)
            if (not severity or SEVERITIES.index(a["severity"]) >= SEVERITIES.index(severity))
            and (not entity or a["entity_name"] == entity)
        ]

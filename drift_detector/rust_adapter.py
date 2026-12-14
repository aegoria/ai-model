"""
rust_adapter.py
---------------
converts events from the rust engine's report into the windows event log style fields the models
and rules were written for (event_id, SubjectUserName, NewProcessName, CommandLine, ..).

reports from engine 2.0 on carry the real process, command and outcome of every event. older ones
only have a description, so for those the missing parts are read from its wording.
"""

from __future__ import annotations

EVENT_IDS = {
    "processexecution": 4688,
    "networkconnection": 5156,
    "fileaccess": 4663,
    "privilegeescalation": 4672,
}
LOGIN_OK, LOGIN_FAILED = 4624, 4625
LEVELS = {"info": "0", "low": "0", "medium": "2", "high": "3", "critical": "4"}


def _failed(event: dict, description: str) -> bool:
    if event.get("outcome"):
        return event["outcome"] == "failure"
    return "failed" in description or "failure" in description


def event_id(event: dict) -> int:
    """the windows event id closest to this event, 0 when there is none."""
    kind = str(event.get("event_type") or "").lower().replace("_", "").replace(" ", "")
    if kind == "authentication":
        return LOGIN_FAILED if _failed(event, str(event.get("description") or "").lower()) else LOGIN_OK
    return EVENT_IDS.get(kind, 0)


def convert_event(event: dict) -> dict:
    number = event_id(event)
    user = event.get("username") or "SYSTEM"
    description = str(event.get("description") or "")
    # only text that is a command line belongs in that field. "failed login by root" is not one
    command = event.get("command") or (description if number == EVENT_IDS["processexecution"] else "")
    return {
        "event_id": number,
        "timestamp": event.get("timestamp") or "",
        "SubjectUserName": user,
        "TargetUserName": user,
        "NewProcessName": event.get("process_name") or "",
        "CommandLine": command,
        "ParentProcessName": "",
        "computer": event.get("hostname") or "unknown",
        "Channel": "Security",
        "Level": LEVELS.get(str(event.get("severity") or "info").lower(), "0"),
        "message": description,
        "IpAddress": event.get("source_ip") or "",
    }


def timeline_events(report: dict) -> list[dict]:
    """the raw timeline entries of a report, without anything that is not an object."""
    timeline = report.get("attack_timeline")
    events = timeline.get("events") if isinstance(timeline, dict) else None
    return [e for e in events or [] if isinstance(e, dict)]

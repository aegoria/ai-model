"""
rust_adapter.py
---------------
converts rust `SecurityReport` telemetry events into the format
expected by the ai-model's `UnifiedEngine.process_event()`.

the rust engine outputs linux/macos-style telemetry events with fields like:
  event_type, username, process_name, source_ip, severity, mitre_technique

the ai-model expects windows event log-style fields:
  event_id, `SubjectUserName`, `NewProcessName`, `CommandLine`, channel, etc.
"""

from __future__ import annotations

# rust event_type → windows event_id mapping
EVENT_TYPE_MAP = {
    "authentication":       4625,   # failed login by default
    "processexecution":     4688,   # new process
    "networkconnection":    5156,   # network connection
    "fileaccess":           4663,   # file access
    "privilegeescalation":  4672,   # special privileges
    "systemevent":          7045,   # service install
}

# description keyword → more specific event classification
DESCRIPTION_EVENT_MAP = {
    "failed login":         4625,   # credential_access
    "failed password":      4625,   # credential_access
    "authentication failure": 4625,
    "successful login":     4624,   # successful auth
    "accepted password":    4624,
    "session opened":       4624,
    "sudo":                 4672,   # privilege_escalation
    "privilege":            4672,
    "su:":                  4672,
    "nmap":                 5156,   # reconnaissance
    "port scan":            5156,
    "network scan":         5156,
    "reverse shell":        5156,   # command_and_control
    "connect back":         5156,
    "nc -e":                5156,
    "scheduled task":       4698,   # persistence
    "crontab":              4698,
    "service":              7045,
    "systemctl":            7045,
}

# severity → windows level mapping
SEVERITY_MAP = {
    "info":     "0",
    "low":      "0",
    "medium":   "2",
    "high":     "3",
    "critical": "4",
}

# description keywords → mitre technique
DESCRIPTION_MITRE_MAP = {
    "brute":            "T1110",
    "failed login":     "T1110",
    "failed password":  "T1110",
    "sudo":             "T1548.003",
    "privilege":        "T1548",
    "nmap":             "T1046",
    "port scan":        "T1046",
    "reverse shell":    "T1059",
    "powershell":       "T1059.001",
    "encoded command":  "T1059.001",
    "mimikatz":         "T1003",
    "lsass":            "T1003.001",
    "crontab":          "T1053.003",
    "scheduled task":   "T1053.005",
    "service install":  "T1543.003",
    "log clear":        "T1070.001",
    "audit log":        "T1070.001",
}

# classification keywords → threat type
DESCRIPTION_CLASSIFICATION_MAP = {
    "failed login":     "brute_force_attack",
    "failed password":  "brute_force_attack",
    "brute":            "brute_force_attack",
    "sudo":             "privilege_escalation",
    "privilege":        "privilege_escalation",
    "nmap":             "reconnaissance",
    "port scan":        "reconnaissance",
    "network scan":     "reconnaissance",
    "reverse shell":    "command_and_control",
    "mimikatz":         "credential_compromise",
    "lsass":            "credential_compromise",
    "crontab":          "persistence_mechanism",
    "scheduled task":   "persistence_mechanism",
    "service":          "persistence_mechanism",
    "powershell":       "malicious_execution",
    "encoded command":  "malicious_execution",
}


def map_event_type(rust_event_type: str, description: str = "") -> int:
    """map rust `EventType` enum string to windows event_id.
    uses description keywords for more specific mapping.
    """
    desc_lower = description.lower()
    for keyword, event_id in DESCRIPTION_EVENT_MAP.items():
        if keyword in desc_lower:
            return event_id

    key = rust_event_type.lower().replace("_", "").replace(" ", "")
    return EVENT_TYPE_MAP.get(key, 4688)


def map_user_fields(event: dict) -> dict:
    """extract and map user-related fields."""
    username = event.get("username") or "SYSTEM"
    return {
        "SubjectUserName": username,
        "TargetUserName": username,
    }


def map_process_fields(event: dict) -> dict:
    """extract and map process-related fields."""
    proc = event.get("process_name") or ""
    desc = event.get("description", "")
    # try to extract process from description
    if not proc and desc:
        for keyword in ["nmap", "ssh", "sshd", "sudo", "bash", "powershell",
                         "cmd.exe", "nc", "curl", "wget", "python"]:
            if keyword in desc.lower():
                proc = keyword
                break
    return {
        "NewProcessName": proc,
        "CommandLine": desc if desc else proc,
        "ParentProcessName": "",
    }


def infer_mitre_technique(event: dict) -> str | None:
    """infer mitre technique from event description and type."""
    if event.get("mitre_technique"):
        return event["mitre_technique"]
    desc = (event.get("description") or "").lower()
    for keyword, technique in DESCRIPTION_MITRE_MAP.items():
        if keyword in desc:
            return technique
    return None


def infer_classification(event: dict) -> str | None:
    """infer threat classification from event description."""
    desc = (event.get("description") or "").lower()
    for keyword, classification in DESCRIPTION_CLASSIFICATION_MAP.items():
        if keyword in desc:
            return classification
    return None


def convert_timeline_event(event: dict) -> dict:
    """
    convert a single rust `AttackTimeline` event into ai-model format.

    input (rust `TimelineEvent`):
        timestamp, event_type, description, severity, source_ip, username

    output (ai-model event):
        event_id, timestamp, `SubjectUserName`, `NewProcessName`, `CommandLine`,
        computer, channel, level, message, `IpAddress`
    """
    event_type_str = event.get("event_type", "systemevent")
    description = event.get("description", "")
    user_fields = map_user_fields(event)
    proc_fields = map_process_fields(event)

    return {
        "event_id":         map_event_type(event_type_str, description),
        "timestamp":        event.get("timestamp", ""),
        "SubjectUserName":  user_fields["SubjectUserName"],
        "TargetUserName":   user_fields["TargetUserName"],
        "NewProcessName":   proc_fields["NewProcessName"],
        "CommandLine":      proc_fields["CommandLine"],
        "ParentProcessName": proc_fields["ParentProcessName"],
        "computer":         event.get("hostname", "unknown"),
        "Channel":          "Security",
        "Level":            SEVERITY_MAP.get(
            (event.get("severity") or "info").lower(), "0"
        ),
        "message":          description,
        "IpAddress":        event.get("source_ip") or "",
        # enrichment metadata
        "_mitre_technique":    infer_mitre_technique(event),
        "_classification":     infer_classification(event),
        "_original_severity":  event.get("severity", ""),
        "_original_event_type": event_type_str,
    }


def convert_report_events(security_report: dict) -> list[dict]:
    """
    extract timeline events from a rust `SecurityReport` and convert them all.
    falls back to building synthetic events from detected_threats if no timeline.
    """
    events = []

    # primary source: attack_timeline.events
    timeline = security_report.get("attack_timeline", {})
    timeline_events = timeline.get("events", [])
    for te in timeline_events:
        events.append(convert_timeline_event(te))

    # if no timeline events, build synthetic events from detected_threats
    if not events:
        threats = security_report.get("detected_threats", {})
        ts = security_report.get("timestamp", "")

        for proc in threats.get("suspicious_processes", []):
            events.append({
                "event_id": 4688,
                "timestamp": ts,
                "SubjectUserName": "SYSTEM",
                "NewProcessName": proc,
                "CommandLine": proc,
                "ParentProcessName": "",
                "computer": "unknown",
                "Channel": "Security",
                "Level": "3",
                "message": f"Suspicious process: {proc}",
                "IpAddress": "",
                "_mitre_technique": "T1059",
                "_classification": "malicious_execution",
            })

        for anomaly in threats.get("network_anomalies", []):
            events.append({
                "event_id": 5156,
                "timestamp": ts,
                "SubjectUserName": "SYSTEM",
                "NewProcessName": "",
                "CommandLine": "",
                "ParentProcessName": "",
                "computer": "unknown",
                "Channel": "Security",
                "Level": "3",
                "message": f"Network anomaly: {anomaly}",
                "IpAddress": "",
                "_mitre_technique": "T1046",
                "_classification": "reconnaissance",
            })

        for i in range(threats.get("failed_login_bursts", 0)):
            events.append({
                "event_id": 4625,
                "timestamp": ts,
                "SubjectUserName": "unknown",
                "NewProcessName": "",
                "CommandLine": "",
                "ParentProcessName": "",
                "computer": "unknown",
                "Channel": "Security",
                "Level": "3",
                "message": f"Failed login burst #{i+1}",
                "IpAddress": "",
                "_mitre_technique": "T1110",
                "_classification": "brute_force_attack",
            })

        for i in range(threats.get("privilege_escalations", 0)):
            events.append({
                "event_id": 4672,
                "timestamp": ts,
                "SubjectUserName": "unknown",
                "NewProcessName": "",
                "CommandLine": "",
                "ParentProcessName": "",
                "computer": "unknown",
                "Channel": "Security",
                "Level": "4",
                "message": f"Privilege escalation #{i+1}",
                "IpAddress": "",
                "_mitre_technique": "T1548",
                "_classification": "privilege_escalation",
            })

    return events

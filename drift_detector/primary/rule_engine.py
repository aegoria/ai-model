"""
primary/rule_engine.py
----------------------
twenty things that are suspicious whatever the model thinks, mostly in windows logs, which the rust
engine does not read. each names its mitre att&ck technique and says how bad it is.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable, NamedTuple

SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class Seen(NamedTuple):
    """what the rules look at. text is in lower case."""

    id: int                 # the windows event id
    command: str
    program: str
    parent: str
    registry_key: str
    recent_failures: int    # failed logins from the same source, counted by the engine


@dataclass(frozen=True)
class Info:
    name: str
    technique: str
    tactic: str
    severity: str
    score_floor: float      # an event that fits scores at least this
    description: str


def _has(pattern: str, text: str) -> bool:
    """no pattern may hold a .* : on a command line of 60,000 characters, made for it, that took 20 seconds."""
    return re.search(pattern, text) is not None


def _after(first: str, then: tuple[str, ...], text: str) -> bool:
    rest = text.partition(first)[2]
    return any(word in rest for word in then)


RULES: list[tuple[Info, Callable[[Seen], bool]]] = [
    (Info("PowerShell Encoded Command", "T1059.001", "Execution", "HIGH", 0.75,
          "PowerShell launched with -EncodedCommand flag, commonly used to obfuscate malicious scripts."),
     lambda e: "powershell" in e.command and _has(r"-e(nc|ncodedcommand)\b", e.command)),
    (Info("PowerShell Download Cradle", "T1059.001", "Execution", "HIGH", 0.8,
          "PowerShell downloading content via WebClient or Invoke-WebRequest - classic malware staging."),
     lambda e: "powershell" in e.command and _has(r"downloadstring|invoke-webrequest|wget\b|curl\b|webclient", e.command)),
    (Info("MSHTA Execution", "T1218.005", "Defense Evasion", "HIGH", 0.78,
          "MSHTA (Microsoft HTML Application Host) used to execute scripts - common LOLBin abuse."),
     lambda e: "mshta.exe" in e.program),
    (Info("Certutil Decode", "T1140", "Defense Evasion", "HIGH", 0.75,
          "Certutil used for decoding/downloading - common technique to bypass security tools."),
     lambda e: "certutil" in e.program and _has(r"-decode|-urlcache|-f\b|download", e.command)),
    (Info("Regsvr32 Squiblydoo", "T1218.010", "Defense Evasion", "HIGH", 0.75,
          "Regsvr32 with /s /n /u flags - classic Squiblydoo technique for AppLocker bypass."),
     lambda e: "regsvr32" in e.program and ("scrobj" in e.command or _after("/s", ("/n", "/u"), e.command))),
    (Info("Rundll32 Suspicious Execution", "T1218.011", "Defense Evasion", "MEDIUM", 0.65,
          "Rundll32 executing non-standard DLL paths - potential LOLBin abuse."),
     lambda e: "rundll32" in e.program and "\\windows\\system32\\" not in e.command),
    (Info("WMIC Remote Process Creation", "T1047", "Execution", "HIGH", 0.72,
          "WMIC used to create processes remotely - lateral movement indicator."),
     lambda e: "wmic" in e.program and _has(r"process\s+call\s+create|/node:", e.command)),
    (Info("Scheduled Task Creation", "T1053.005", "Persistence", "MEDIUM", 0.6,
          "Schtasks used to create or modify scheduled tasks - common persistence mechanism."),
     lambda e: "schtasks" in e.program and _has(r"/create|/change", e.command)),
    (Info("Service Binary Path Modification", "T1543.003", "Persistence", "HIGH", 0.82,
          "SC.exe modifying service binary path - used in T1543.003 Service Hijacking."),
     lambda e: "sc.exe" in e.program and _after("config", ("binpath",), e.command)),
    (Info("Registry Run Key Persistence", "T1547.001", "Persistence", "MEDIUM", 0.6,
          "Registry modification to Run/RunOnce keys for autostart persistence."),
     lambda e: e.id == 13 and "\\software\\microsoft\\windows\\currentversion\\run" in e.registry_key),
    # under the alert threshold on purpose: administrators do this all day. it adds context when
    # something else about the event is unusual
    (Info("Special Privilege Logon", "T1078", "Privilege Escalation", "MEDIUM", 0.45,
          "Account logged on with special/administrative privileges (Event 4672)."),
     lambda e: e.id == 4672),
    (Info("Explicit Credential Use", "T1550.002", "Lateral Movement", "HIGH", 0.7,
          "Logon using explicit credentials (Event 4648) - pass-the-hash or credential theft indicator."),
     lambda e: e.id == 4648),
    (Info("LSASS Access Attempt", "T1003.001", "Credential Access", "CRITICAL", 0.92,
          "Process accessing lsass.exe - credential dumping indicator (Mimikatz, procdump, etc.)."),
     lambda e: "lsass" in e.command + e.program and not _has(r"antivirus|defender|protection", e.program)),
    (Info("Mimikatz Keyword", "T1003", "Credential Access", "CRITICAL", 0.97,
          "Mimikatz-related keyword detected in command line - credential dumping tool."),
     lambda e: _has(r"mimikatz|sekurlsa|lsadump|kerberos::pt", e.command)),
    (Info("Brute Force Login Burst", "T1110", "Credential Access", "HIGH", 0.78,
          "Many failed logins from one source within ten minutes."),
     lambda e: e.id in (4625, 4771) and e.recent_failures >= 5),
    (Info("Net User/Group Enumeration", "T1087", "Discovery", "MEDIUM", 0.62,
          "Net.exe used to enumerate users or groups - account discovery."),
     lambda e: _has(r"\bnet1?(\.exe)?\"?\s+(user|group|localgroup|accounts)\b", e.command)),
    (Info("Audit Log Cleared", "T1070.001", "Defense Evasion", "CRITICAL", 0.95,
          "Security audit log cleared (Event 1102) - attacker covering tracks."),
     lambda e: e.id == 1102),
    (Info("Network Share Access", "T1021.002", "Lateral Movement", "MEDIUM", 0.55,
          "Network share accessed (Event 5140) - possible lateral movement."),
     lambda e: e.id == 5140),
    (Info("Office Application Spawning Shell", "T1566.001", "Initial Access", "CRITICAL", 0.9,
          "Office application spawning cmd.exe or PowerShell - macro-based attack indicator."),
     lambda e: _has(r"winword|excel|powerpnt|outlook", e.parent) and _has(r"cmd\.exe|powershell|wscript|cscript", e.program)),
    (Info("BITSAdmin Transfer", "T1197", "Defense Evasion", "HIGH", 0.75,
          "BITSAdmin used to transfer files - abused for C2 communication and exfiltration."),
     lambda e: "bitsadmin" in e.program and _has(r"/transfer|/addfile|/create", e.command)),
]


class RuleEngine:
    def __init__(self):
        self.rules = list(RULES)

    def evaluate(self, event: dict) -> dict:
        """
        every rule that fits, as fired_rules, and what follows from them: rule_score, the highest floor,
        highest_severity, techniques and tactics.
        """
        seen = Seen(
            id=_number(event.get("event_id")),
            command=str(event.get("CommandLine") or "").lower(),
            program=str(event.get("NewProcessName") or "").lower(),
            parent=str(event.get("ParentProcessName") or "").lower(),
            registry_key=str(event.get("TargetObject") or "").lower(),
            recent_failures=event.get("_recent_failures") or 0,
        )
        fired = [info for info, fits in self.rules if fits(seen)]
        return {
            "rule_score": max((r.score_floor for r in fired), default=0.0),
            "fired_rules": [asdict(r) for r in fired],
            "highest_severity": max((r.severity for r in fired), key=SEVERITIES.index, default=None),
            "techniques": sorted({r.technique for r in fired}),
            "tactics": sorted({r.tactic for r in fired}),
        }


def _number(value) -> int:
    try:
        return int(value or 0)
    except (ValueError, TypeError):
        return 0

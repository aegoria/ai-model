"""
primary/rule_engine.py
----------------------
deterministic rule layer that runs alongside the online ml scorer.

why rules alongside ml?
-----------------------
  • rules fire immediately with zero warmup - day-one protection
  • known-bad patterns (e.g. mimikatz on cmdline) should always alert,
    regardless of what the model thinks
  • rules are interpretable: analysts know exactly why an alert fired
  • rules add a guaranteed score floor that the ml can only increase, not lower

each rule maps to a mitre att&ck technique so alerts are directly
actionable by security teams.

rule structure
--------------
  name        : human-readable rule name
  technique   : mitre att&ck id (e.g. t1059.001)
  tactic      : att&ck tactic name
  severity    : base severity if rule fires (low / medium / high / critical)
  score_floor : minimum anomaly score when this rule fires [0-1]
  match()     : callable that returns true/false given a raw event dict

rule evaluation
---------------
all rules are evaluated for every event.  the result is:
  • list of fired rules (may be empty)
  • rule_score   : max score_floor across all fired rules
  • rule_details : list of dicts with name/technique/tactic/severity

the rule_score is combined with the ml score in the unified engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


# ---------------------------------------------------------------------------
# rule definition
# ---------------------------------------------------------------------------

@dataclass
class Rule:
    name:        str
    technique:   str              # mitre att&ck technique id
    tactic:      str              # att&ck tactic
    severity:    str              # low / medium / high / critical
    score_floor: float            # guaranteed anomaly score minimum
    description: str
    match:       Callable[[dict], bool] = field(repr=False)

    def evaluate(self, event: dict) -> bool:
        try:
            return bool(self.match(event))
        except Exception:
            return False

    def to_dict(self) -> dict:
        return {
            "name":        self.name,
            "technique":   self.technique,
            "tactic":      self.tactic,
            "severity":    self.severity,
            "score_floor": self.score_floor,
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# rule helpers
# ---------------------------------------------------------------------------

def _cmd(event: dict) -> str:
    return str(event.get("CommandLine", "") or "").lower()

def _proc(event: dict) -> str:
    return str(event.get("NewProcessName", "") or "").lower()

def _parent(event: dict) -> str:
    return str(event.get("ParentProcessName", "") or "").lower()

def _user(event: dict) -> str:
    return str(event.get("SubjectUserName", event.get("user", "")) or "").lower()

def _eid(event: dict) -> int:
    try:
        return int(event.get("event_id", 0) or 0)
    except (ValueError, TypeError):
        return 0

def _contains(s: str, *patterns: str) -> bool:
    return any(p in s for p in patterns)

def _re_search(pattern: str, s: str) -> bool:
    return bool(re.search(pattern, s, re.IGNORECASE))


# ---------------------------------------------------------------------------
# rule catalog (aligned to mitre att&ck)
# ---------------------------------------------------------------------------

RULES: list[Rule] = [

    # ── execution ──────────────────────────────────────────────────────────

    Rule(
        name        = "PowerShell Encoded Command",
        technique   = "T1059.001",
        tactic      = "Execution",
        severity    = "HIGH",
        score_floor = 0.75,
        description = "PowerShell launched with -EncodedCommand flag, commonly used to obfuscate malicious scripts.",
        match       = lambda e: (
            _contains(_cmd(e), "powershell") and
            _re_search(r"-e(nc|ncodedcommand)\b", _cmd(e))
        ),
    ),

    Rule(
        name        = "PowerShell Download Cradle",
        technique   = "T1059.001",
        tactic      = "Execution",
        severity    = "HIGH",
        score_floor = 0.80,
        description = "PowerShell downloading content via WebClient or Invoke-WebRequest - classic malware staging.",
        match       = lambda e: (
            _contains(_cmd(e), "powershell") and
            _re_search(r"downloadstring|invoke-webrequest|wget\b|curl\b|webclient", _cmd(e))
        ),
    ),

    Rule(
        name        = "MSHTA Execution",
        technique   = "T1218.005",
        tactic      = "Defense Evasion",
        severity    = "HIGH",
        score_floor = 0.78,
        description = "MSHTA (Microsoft HTML Application Host) used to execute scripts - common LOLBin abuse.",
        match       = lambda e: _contains(_proc(e), "mshta.exe"),
    ),

    Rule(
        name        = "Certutil Decode",
        technique   = "T1140",
        tactic      = "Defense Evasion",
        severity    = "HIGH",
        score_floor = 0.75,
        description = "Certutil used for decoding/downloading - common technique to bypass security tools.",
        match       = lambda e: (
            _contains(_proc(e), "certutil") and
            _re_search(r"-decode|-urlcache|-f\b|download", _cmd(e))
        ),
    ),

    Rule(
        name        = "Regsvr32 Squiblydoo",
        technique   = "T1218.010",
        tactic      = "Defense Evasion",
        severity    = "HIGH",
        score_floor = 0.75,
        description = "Regsvr32 with /s /n /u flags - classic Squiblydoo technique for AppLocker bypass.",
        match       = lambda e: (
            _contains(_proc(e), "regsvr32") and
            _re_search(r"/s.*(/n|/u)|scrobj", _cmd(e))
        ),
    ),

    Rule(
        name        = "Rundll32 Suspicious Execution",
        technique   = "T1218.011",
        tactic      = "Defense Evasion",
        severity    = "MEDIUM",
        score_floor = 0.65,
        description = "Rundll32 executing non-standard DLL paths - potential LOLBin abuse.",
        match       = lambda e: (
            _contains(_proc(e), "rundll32") and
            not _re_search(r"\\windows\\system32\\", _cmd(e))
        ),
    ),

    Rule(
        name        = "WMIC Remote Process Creation",
        technique   = "T1047",
        tactic      = "Execution",
        severity    = "HIGH",
        score_floor = 0.72,
        description = "WMIC used to create processes remotely - lateral movement indicator.",
        match       = lambda e: (
            _contains(_proc(e), "wmic") and
            _re_search(r"process\s+call\s+create|/node:", _cmd(e))
        ),
    ),

    # ── persistence ────────────────────────────────────────────────────────

    Rule(
        name        = "Scheduled Task Creation",
        technique   = "T1053.005",
        tactic      = "Persistence",
        severity    = "MEDIUM",
        score_floor = 0.60,
        description = "Schtasks used to create or modify scheduled tasks - common persistence mechanism.",
        match       = lambda e: (
            _contains(_proc(e), "schtasks") and
            _re_search(r"/create|/change", _cmd(e))
        ),
    ),

    Rule(
        name        = "Service Binary Path Modification",
        technique   = "T1543.003",
        tactic      = "Persistence",
        severity    = "HIGH",
        score_floor = 0.82,
        description = "SC.exe modifying service binary path - used in T1543.003 Service Hijacking.",
        match       = lambda e: (
            _contains(_proc(e), "sc.exe") and
            _re_search(r"config.*binpath", _cmd(e))
        ),
    ),

    Rule(
        name        = "Registry Run Key Persistence",
        technique   = "T1547.001",
        tactic      = "Persistence",
        severity    = "MEDIUM",
        score_floor = 0.60,
        description = "Registry modification to Run/RunOnce keys for autostart persistence.",
        match       = lambda e: (
            _eid(e) == 13 and   # sysmon registry value set
            _re_search(r"\\software\\microsoft\\windows\\currentversion\\run", 
                       str(e.get("TargetObject", "") or "").lower())
        ),
    ),

    # ── privilege escalation ───────────────────────────────────────────────

    Rule(
        name        = "Special Privilege Logon",
        technique   = "T1078",
        tactic      = "Privilege Escalation",
        severity    = "MEDIUM",
        # below the alert threshold on purpose: administrators do this all day. it adds context
        # when something else about the event is unusual
        score_floor = 0.45,
        description = "Account logged on with special/administrative privileges (Event 4672).",
        match       = lambda e: _eid(e) == 4672,
    ),

    Rule(
        name        = "Explicit Credential Use",
        technique   = "T1550.002",
        tactic      = "Lateral Movement",
        severity    = "HIGH",
        score_floor = 0.70,
        description = "Logon using explicit credentials (Event 4648) - pass-the-hash or credential theft indicator.",
        match       = lambda e: _eid(e) == 4648,
    ),

    # ── credential access ──────────────────────────────────────────────────

    Rule(
        name        = "LSASS Access Attempt",
        technique   = "T1003.001",
        tactic      = "Credential Access",
        severity    = "CRITICAL",
        score_floor = 0.92,
        description = "Process accessing lsass.exe - credential dumping indicator (Mimikatz, procdump, etc.).",
        match       = lambda e: (
            _re_search(r"lsass", _cmd(e) + _proc(e)) and
            not _re_search(r"antivirus|defender|protection", _proc(e))
        ),
    ),

    Rule(
        name        = "Mimikatz Keyword",
        technique   = "T1003",
        tactic      = "Credential Access",
        severity    = "CRITICAL",
        score_floor = 0.97,
        description = "Mimikatz-related keyword detected in command line - credential dumping tool.",
        match       = lambda e: _re_search(r"mimikatz|sekurlsa|lsadump|kerberos::pt", _cmd(e)),
    ),

    Rule(
        name        = "Brute Force Login Burst",
        technique   = "T1110",
        tactic      = "Credential Access",
        severity    = "HIGH",
        score_floor = 0.78,
        description = "Many failed logins from one source within ten minutes.",
        # one failure is a typo. the engine counts recent ones per source and passes the number in
        match       = lambda e: _eid(e) in {4625, 4771} and int(e.get("_recent_failures") or 0) >= 5,
    ),

    # ── discovery ─────────────────────────────────────────────────────────

    Rule(
        name        = "Net User/Group Enumeration",
        technique   = "T1087",
        tactic      = "Discovery",
        severity    = "MEDIUM",
        score_floor = 0.62,
        description = "Net.exe used to enumerate users or groups - account discovery.",
        match       = lambda e: _re_search(r"net\s+(user|group|localgroup|accounts)", _cmd(e)),
    ),

    Rule(
        name        = "Audit Log Cleared",
        technique   = "T1070.001",
        tactic      = "Defense Evasion",
        severity    = "CRITICAL",
        score_floor = 0.95,
        description = "Security audit log cleared (Event 1102) - attacker covering tracks.",
        match       = lambda e: _eid(e) == 1102,
    ),

    # ── lateral movement ──────────────────────────────────────────────────

    Rule(
        name        = "Network Share Access",
        technique   = "T1021.002",
        tactic      = "Lateral Movement",
        severity    = "MEDIUM",
        score_floor = 0.55,
        description = "Network share accessed (Event 5140) - possible lateral movement.",
        match       = lambda e: _eid(e) == 5140,
    ),

    Rule(
        name        = "Office Application Spawning Shell",
        technique   = "T1566.001",
        tactic      = "Initial Access",
        severity    = "CRITICAL",
        score_floor = 0.90,
        description = "Office application spawning cmd.exe or PowerShell - macro-based attack indicator.",
        match       = lambda e: (
            _re_search(r"winword|excel|powerpnt|outlook", _parent(e)) and
            _re_search(r"cmd\.exe|powershell|wscript|cscript", _proc(e))
        ),
    ),

    # ── exfiltration ──────────────────────────────────────────────────────

    Rule(
        name        = "BITSAdmin Transfer",
        technique   = "T1197",
        tactic      = "Defense Evasion",
        severity    = "HIGH",
        score_floor = 0.75,
        description = "BITSAdmin used to transfer files - abused for C2 communication and exfiltration.",
        match       = lambda e: (
            _contains(_proc(e), "bitsadmin") and
            _re_search(r"/transfer|/addfile|/create", _cmd(e))
        ),
    ),
]


# ---------------------------------------------------------------------------
# `RuleEngine`
# ---------------------------------------------------------------------------

class RuleEngine:
    """
    evaluates all rules against a single event.

    parameters
    ----------
    rules : list of rule objects (defaults to the built-in catalog)
    """

    def __init__(self, rules: list[Rule] | None = None):
        # a copy, so add_rule on one engine does not change every other one
        self.rules = list(RULES if rules is None else rules)

    def evaluate(self, event: dict) -> dict:
        """
        evaluate all rules against an event.

        returns
        -------
        dict with:
            rule_score      float [0-1]  - max score_floor of fired rules
            fired_rules     list[dict]   - details of each fired rule
            rule_count      int
            highest_severity str
        """
        fired    = []
        max_score = 0.0

        for rule in self.rules:
            if rule.evaluate(event):
                fired.append(rule.to_dict())
                max_score = max(max_score, rule.score_floor)

        severity_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        highest = "LOW"
        for r in fired:
            if severity_order.get(r["severity"], 0) > severity_order.get(highest, 0):
                highest = r["severity"]

        return {
            "rule_score":       round(max_score, 4),
            "fired_rules":      fired,
            "rule_count":       len(fired),
            "highest_severity": highest if fired else None,
            "techniques":       sorted({r["technique"] for r in fired}),
            "tactics":          sorted({r["tactic"] for r in fired}),
        }

    def add_rule(self, rule: Rule) -> None:
        """add a custom rule to the engine."""
        self.rules.append(rule)

    def rule_names(self) -> list[str]:
        return [r.name for r in self.rules]

    def __len__(self) -> int:
        return len(self.rules)

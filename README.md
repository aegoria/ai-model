# CyberSec-AI — Intelligent Security Log Monitoring System

An AI-powered cybersecurity monitoring platform that collects Windows audit logs, detects threats in real time, and protects its own models against adversarial poisoning attacks.

---

## Table of Contents

- [Overview](#overview)
- [File Structure](#file-structure)
- [How the Two AI Models Work Together](#how-the-two-ai-models-work-together)
- [Installation](#installation)
- [Running the System](#running-the-system)
- [Understanding Alerts](#understanding-alerts)
- [Weekly Poison Audit](#weekly-poison-audit)
- [Testing with Your Own Log Files](#testing-with-your-own-log-files)
- [Configuration](#configuration)

---

## Overview

Modern operating systems generate thousands of security events per minute. This platform automates the analysis of those events using two AI models that operate on different time scales:

- **Primary Model** — runs every day, scores each event individually as it arrives, fires alerts within milliseconds
- **Secondary Model** — runs every Sunday, audits whether the primary model has been corrupted by an attacker feeding it poisoned data

Together they provide both immediate threat detection and long-term model integrity protection.

---


## File Structure

```
project/
│
├── README.md
├── parse_logs.py                        ← Parses .evtx and .json log files
│
├── unified_engine.py                    ← Main entry point for daily & weekly runs
│
├── primary/                             ── PRIMARY MODEL (daily)
│   ├── realtime_scorer.py               ← Online ML: Isolation Forest + SGD-OCSVM
│   ├── rule_engine.py                   ← 18 MITRE ATT&CK deterministic rules
│   ├── alert_generator.py               ← Alert creation, deduplication, storage
│   └── model_health.py                  ← Canary tests, snapshots, freeze/rollback
│
├── secondary/                           ── SECONDARY MODEL (weekly)
│   └── poison_detector.py               ← 4-test poison audit of the primary model
│
├── detectors/                           ── Historical batch sub-detectors
│   ├── ueba.py                          ← User behaviour anomalies
│   ├── process.py                       ← Suspicious command-line analysis
│   ├── lateral.py                       ← Lateral movement detection
│   └── temporal.py                      ← Time-of-day anomalies
│
├── features.py                          ← Feature engineering (O(n log n))
├── fusion.py                            ← Score fusion (weighted/max/geometric)
├── pipeline.py                          ← Batch secondary model pipeline
├── baseline_profiler.py                 ← Statistical behavioural profiles
├── drift_comparator.py                  ← PSI + KS + Z-score drift tests
├── long_term_monitor.py                 ← Multi-week slow-drift detection
├── log_store.py                         ← Date-partitioned log storage
└── batch_runner.py                      ← CLI batch job orchestrator


Runtime directories (auto-created):
│
├── primary_health/
│   ├── canary_ledger.json               ← Daily sensitivity scores (15 canary events)
│   ├── score_ledger.json                ← Daily score distribution stats
│   ├── poison_audit_log.jsonl           ← Weekly audit results
│   ├── reference_snapshot.pkl           ← Clean baseline (saved on first Sunday)
│   ├── snapshot_weekly_<timestamp>.pkl  ← Rolling clean checkpoints (last 4 kept)
│   └── live_scorer.pkl                  ← Persisted primary model state
│
├── scored_output/
│   └── scored_<YYYY-MM-DD>.csv          ← Daily scored events
│
└── alerts.jsonl                         ← All alerts from both models
```

---

## How the Two AI Models Work Together

### Primary Model — what it does

The primary model scores every single incoming event individually as it arrives. It uses two layers of detection running simultaneously:

**Layer 1 — Isolation Forest:** Trained on a rolling buffer of the last 2,000 events. Automatically retrains every 200 events so it adapts to the machine's normal behaviour over time. Gives stable, high-quality anomaly scores.

**Layer 2 — SGD One-Class SVM:** Updates on every single event with an online `partial_fit` call. Adapts instantly when behaviour shifts. Covers the cold-start period before the Isolation Forest has enough data.

On top of the ML, a **Rule Engine** runs 18 deterministic rules mapped to MITRE ATT&CK techniques. Rules fire regardless of what the ML thinks — known-bad patterns like Mimikatz on the command line, audit log clears, or Office spawning PowerShell always generate an alert from day one with zero warmup.

### Secondary Model — what it does

The secondary model does not detect threats in logs. Its only job is to detect whether the primary model has been corrupted.

Because the primary model learns continuously, an attacker who can influence what events reach the endpoint could slowly feed it "normal-looking" malicious events — training it to ignore attack patterns over time. This is called **model poisoning**.

Every Sunday the secondary model runs four tests:

| Test | Method | What it catches |
|---|---|---|
| Canary Trend | Linear regression on 7-day canary scores | Primary becoming less sensitive to known-bad events |
| Score Suppression | KS test on daily score histograms | Scores shifting systematically lower across all events |
| Buffer Contamination | Feature audit of training buffer | Attacker injecting attack-pattern events as training data |
| Sensitivity Delta | Re-score canaries on reference vs current model | Drift away from the original clean model baseline |

### Verdict and action

| Poison Score | Verdict | Automatic Action |
|---|---|---|
| 0.00 – 0.19 | CLEAN | Take weekly snapshot as new clean checkpoint |
| 0.20 – 0.39 | WATCH | Alert security team, no model change |
| 0.40 – 0.64 | SUSPICIOUS | **Freeze** primary learning (scoring continues) |
| 0.65 – 1.00 | POISONED | **Freeze + rollback** to last pre-attack snapshot |

When the primary is frozen, it continues to score and alert normally — the only thing suspended is its online learning, so the attack cannot progress further.

---

## Installation

**Dependencies:**

```bash
pip install scikit-learn pandas numpy scipy python-evtx pyarrow
```

- `scikit-learn >= 1.3` — ML models
- `pandas >= 2.0` — data handling
- `numpy >= 1.24` — numerical operations
- `scipy >= 1.11` — statistical tests (KS, linear regression)
- `python-evtx` — required for `.evtx` file parsing
- `pyarrow` — optional, enables Parquet storage (3–5× smaller than CSV)

---

## Running the System

### Daily run (every day — processes that day's logs)

```bash
python unified_engine.py --daily logs/Security.evtx
python unified_engine.py --daily logs/today.json
```

This scores all events, generates alerts, records canary scores, and saves output to `scored_output/scored_<date>.csv`.

### Weekly audit (every Sunday — checks primary model integrity)

```bash
python unified_engine.py --weekly
```

This reads the past 7 days of canary and score ledgers and runs the full poison audit.

### Full run (daily + weekly together — useful for testing)

```bash
python unified_engine.py --full logs/today.json
```

### Recommended cron schedule

```cron
# Daily at 01:00
0 1 * * * cd /path/to/project && python unified_engine.py --daily logs/$(date +\%Y-\%m-\%d).json

# Weekly on Sunday at 03:00
0 3 * * 0 cd /path/to/project && python unified_engine.py --weekly
```

---

## Understanding Alerts

Alerts are stored in `alerts.jsonl` — one JSON object per line.

**Alert sources:**

| Source | Meaning |
|---|---|
| `PRIMARY_ML` | ML anomaly score exceeded threshold |
| `PRIMARY_RULE` | A deterministic MITRE ATT&CK rule fired |
| `PRIMARY_ML+RULE` | Both ML and rule fired on the same event |
| `SECONDARY_INTEGRITY` | Secondary model flagged primary model poisoning |

**Severity levels:**

| Severity | ML Score | Description |
|---|---|---|
| CRITICAL | ≥ 0.85 | Immediate action required |
| HIGH | ≥ 0.65 | Investigate promptly |
| MEDIUM | ≥ 0.40 | Monitor closely |
| LOW | < 0.40 | Informational |

**Viewing alerts from the CLI:**

```bash
# All alerts
python unified_engine.py --alerts

# Only HIGH and CRITICAL
python unified_engine.py --alerts --severity HIGH

# For a specific user or machine
python unified_engine.py --alerts --entity wardog
python unified_engine.py --alerts --entity WORKSTATION5

# Check model health status
python unified_engine.py --status

# See all past weekly audit results
python unified_engine.py --audit-history
```

**Alert fields:**

```json
{
  "alert_id": "3f8a1c...",
  "source": "PRIMARY_RULE",
  "severity": "CRITICAL",
  "status": "OPEN",
  "entity_name": "wardog",
  "entity_type": "user",
  "timestamp": "2024-03-04T02:31:00Z",
  "final_score": 0.95,
  "fired_rules": [{ "name": "Audit Log Cleared", "technique": "T1070.001", ... }],
  "novelty_flags": ["new user→host edge: wardog→WORKSTATION5"],
  "techniques": ["T1070.001"],
  "tactics": ["Defense Evasion"],
  "recommended_actions": ["Audit log cleared — immediately capture remaining logs", ...]
}
```

---

## Weekly Poison Audit

The audit result is saved to `primary_health/poison_audit_log.jsonl` and printed to the console on every Sunday run. Example output:

```
══════════════════════════════════════════════════════════
  WEEKLY POISON AUDIT  —  2024-03-10
══════════════════════════════════════════════════════════
  Verdict      : ◆ SUSPICIOUS
  Poison score : 0.400
──────────────────────────────────────────────────────────
  Signals:
    Canary trend        : 1.000  (slope=-0.0975/day)
    Score suppression   : 0.000
    Buffer contamination: 0.000
    Sensitivity delta   : 0.000
──────────────────────────────────────────────────────────
  Findings:
    • Canary trend: DECLINING — 0.820 → 0.280 over 7 days
    • Suppressed canary: score dropped 0.533 → 'mimikatz.exe ...'
    • Suppressed canary: score dropped 0.546 → 'powershell.exe -enc ...'
──────────────────────────────────────────────────────────
  Actions:
    → Primary model FROZEN — scoring continues, learning halted
══════════════════════════════════════════════════════════
```

**Canary events** are 15 fixed synthetic events representing clear attack patterns — Mimikatz, PowerShell encoded commands, audit log clears, LSASS access, Office macro spawns, etc. A healthy primary model should score these >= 0.65 at all times. Declining canary scores are the earliest signal of poisoning.

---

## Testing with Your Own Log Files

Both `.evtx` and `.json`/`.ndjson` formats are supported and auto-detected by file extension.

**Single file:**
```bash
python unified_engine.py --daily path/to/Security.evtx
python unified_engine.py --daily path/to/audit_log.json
```

**Multiple files simulating a week of runs:**
```bash
python unified_engine.py --daily logs/monday.evtx
python unified_engine.py --daily logs/tuesday.evtx
# ... one per day ...
python unified_engine.py --daily logs/saturday.evtx
python unified_engine.py --weekly
```

The engine persists state between runs (`primary_health/live_scorer.pkl`), so each daily run builds on the previous one exactly as it would in production.

**Verify your file parses correctly:**
```bash
python parse_logs.py your_file.evtx
# Prints column names and first few rows
```

**Supported JSON layouts:**
- NDJSON — one JSON object per line (most common)
- Single JSON array — `[{...}, {...}]`
- Wrapper object with `stdout` field — Invoke-AtomicTest output format

---

## Configuration

All thresholds can be overridden from the CLI or when instantiating `UnifiedEngine` in Python:

| Parameter | Default | Description |
|---|---|---|
| `--ml-threshold` | 0.65 | ML anomaly score at which to generate an alert |
| `--rule-threshold` | 0.55 | Rule engine score at which to generate an alert |
| `--health-dir` | `./primary_health` | Model snapshots and ledger storage |
| `--alert-path` | `./alerts.jsonl` | Alert store location |
| `--output-dir` | `./scored_output` | Daily scored CSV output directory |

**Tuning guidance:**

- Fewer false positives → raise `--ml-threshold` to 0.70–0.80
- More sensitivity → lower `--ml-threshold` to 0.50–0.60
- Noisy environment with many legitimate admin events → raise contamination in `UnifiedEngine(contamination=0.05)`

**Maintenance mode** — suppresses alert generation during planned system updates while continuing to collect and score logs:

```python
from unified_engine import UnifiedEngine
engine = UnifiedEngine()
engine.enable_maintenance_mode(duration_minutes=120)
```

---

## Dataset Source

[https://github.com/OTRF/Security-Datasets](https://github.com/OTRF/Security-Datasets)

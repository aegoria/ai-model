# Behavioral Drift Detection — Secondary AI Model Architecture

## Overview

This document describes the design of a secondary AI model that sits alongside
the primary event-ingestion pipeline and emits a per-event anomaly score (0–1)
indicating how far each event deviates from established behavioral baselines.
The source data is Windows Event Log audit records in `.evtx` or JSON (NDJSON)
format, as produced by `parse_logs.py`.

---

## Problem Framing

Behavioral drift is not a single phenomenon. An attacker may:

- **Change *who* does something** — a user logs in from a new host for the
  first time (UEBA drift)
- **Change *what* runs** — a new command-line pattern appears, e.g. PowerShell
  with `-EncodedCommand` spawned from `sc.exe` (process drift)
- **Change *where* access flows** — authentication hop A→B→C forms a path not
  seen in baseline (lateral movement drift)
- **Change *when* it happens** — activity at 2 AM from an account that is
  normally only active 9–5 (temporal drift)

Each of these is a different signal space. A single model would either miss
subtle signals or be swamped by noise. The architecture therefore uses **four
specialised sub-detectors** fused by a configurable score fusion layer.

---

## Architecture Diagram

```
 Windows Audit Logs (.json / .evtx)
            │
            ▼
    ┌───────────────┐
    │  parse_logs   │   (parse_logs.py)
    │  DataFrame    │
    └───────┬───────┘
            │
            ▼
 ┌──────────────────────────┐
 │    Feature Engineering   │   (features.py)
 │                          │
 │  USER feats (6)          │  rolling logon rates, failed auths,
 │  PROCESS feats (8)       │  cmdline entropy, n-gram tokens,
 │  GRAPH feats (6)         │  src→dst fan-out, new-edge flag,
 │  TEMPORAL feats (9)      │  hour-of-day cyclical, inter-event Δt
 └────┬────┬────┬──────┬────┘
      │    │    │      │
      ▼    ▼    ▼      ▼
  ┌──────────────────────────────────────────┐
  │              Sub-Detectors               │
  │                                          │
  │  UEBADetector          IsolationForest   │
  │  ProcessDetector       TF-IDF + IF       │
  │  LateralMovementDetector  IF             │
  │  TemporalDetector      GMM               │
  └──────┬───────┬────────┬──────────┬───────┘
         │       │        │          │
         ▼       ▼        ▼          ▼
      score   score    score      score   ← each in [0, 1]
         │       │        │          │
         └───────┴────────┴──────────┘
                          │
                 ┌────────▼────────┐
                 │   ScoreFusion   │   (fusion.py)
                 │                 │
                 │  weighted_mean  │  configurable strategy
                 │  max            │
                 │  softmax_w      │
                 │  geometric_mean │
                 └────────┬────────┘
                          │
              ┌───────────▼─────────────┐
              │   per-event output       │
              │                          │
              │  anomaly_score  [0–1]    │
              │  severity       band     │
              │  is_anomaly     bool     │
              │  score_ueba              │
              │  score_process           │
              │  score_lateral           │
              │  score_temporal          │
              └──────────────────────────┘
```

---

## Sub-Detector Design

### 1. UEBA Detector  (`detectors/ueba.py`)

| Property       | Value |
|----------------|-------|
| Algorithm      | Isolation Forest |
| Feature space  | 6 numeric (rolling user stats) |
| Drift target   | Per-user behavioural change |
| Training mode  | Unsupervised, transductive or incremental |

**Features:** `user_logon_rate_1h`, `user_failed_logon_1h`,
`user_unique_hosts_1h`, `user_priv_use_1h`, `user_process_diversity`,
`user_encoded`

**Why Isolation Forest:** User stats are low-dimensional numerical vectors
where anomalies are sparse. IF partitions the space randomly; points that
are isolated in few splits are anomalous. No class labels needed.

---

### 2. Process Detector  (`detectors/process.py`)

| Property       | Value |
|----------------|-------|
| Algorithm      | TF-IDF (char 2–4 n-grams) + Isolation Forest |
| Feature space  | Sparse TF-IDF + 8 numeric features |
| Drift target   | Novel command-line patterns / LOLBin abuse |
| Training mode  | Unsupervised |

**Why character n-gram TF-IDF:** Attackers often obfuscate command lines at
the token level but cannot hide character-level subword patterns (e.g. the
`-enc` in `-EncodedCommand` or the `iex` in `Invoke-Expression`). Character
n-grams capture these without a static keyword list.

**Why combine with numeric features:** Shannon entropy catches random-looking
strings (base64 payloads); parent-is-office flags the classic macro→shell
pivot; suspicious token count provides a fast pre-signal.

---

### 3. Lateral Movement Detector  (`detectors/lateral.py`)

| Property       | Value |
|----------------|-------|
| Algorithm      | Isolation Forest on graph-edge features |
| Feature space  | 6 features (degree, edge novelty, privilege) |
| Drift target   | Unusual authentication paths / pivoting |
| Training mode  | Unsupervised |

**Why graph features over raw IP/user columns:** Lateral movement is defined
by *relationships* — A reaching B, then B reaching C. Fan-out degree,
in-degree, and new-edge flags express this compactly without needing a full
graph database. The `is_new_edge` flag alone catches pass-the-hash attacks
where a credential is used to reach a host it has never previously touched.

**`explain()` method:** Returns a human-readable reason string per event
(e.g. "new src→dst edge; high fan-out (7 hosts/1h)") for analyst review.

---

### 4. Temporal Detector  (`detectors/temporal.py`)

| Property       | Value |
|----------------|-------|
| Algorithm      | Gaussian Mixture Model (fallback: z-score) |
| Feature space  | 9 temporal features |
| Drift target   | Time-of-day / weekday behavioural shifts |
| Training mode  | Unsupervised |

**Why GMM:** Normal user activity is *multi-modal* — there are distinct
clusters for early morning check-ins, core hours, and perhaps a late-evening
burst. A single Gaussian would flag all early-morning events. GMM learns each
cluster; events that fall between all clusters score as anomalous.

**Cyclical encoding:** `hour_sin` / `hour_cos` ensure that 23:59 and 00:01
are treated as adjacent, not maximally distant.

**Fallback path:** With < 50 samples a GMM is unreliable; the detector
automatically switches to z-score anomaly detection.

---

## Score Fusion  (`fusion.py`)

The four sub-scores are fused into one value in [0, 1]:

| Strategy         | Behaviour | Best for |
|------------------|-----------|----------|
| `weighted_mean`  | Weighted average (default) | Balanced, tunable |
| `max`            | Maximum sub-score wins | High recall |
| `softmax_weighted` | Softmax-normalised weights | Relative importance tuning |
| `geometric_mean` | Penalises single-detector spikes | High precision |

**Default weights:** process (0.35) > ueba (0.25) = lateral (0.25) > temporal
(0.15). Process gets the highest weight because command-line evidence is highly
specific; temporal gets the lowest because off-hours activity alone is noisy.

**Severity bands:**

| Score   | Label    |
|---------|----------|
| 0.85–1.0 | CRITICAL |
| 0.65–0.85 | HIGH    |
| 0.40–0.65 | MEDIUM  |
| 0.00–0.40 | LOW     |

---

## Operating Modes

### Transductive (single-file analysis)
Fit and score the same dataset. Use for forensic analysis of a captured log
file where the baseline and the investigation window are the same file.

```python
pipeline = DriftDetectionPipeline()
result   = pipeline.run("audit.json")
```

### Incremental (production streaming)
Fit on a historical window of known-normal events, then score live events.
Models can be persisted between runs.

```python
pipeline.run_incremental(baseline_df, live_df)
pipeline.save_models("./models/")
# next run:
pipeline.load_models("./models/")
```

---

## File Layout

```
drift_detector/
├── features.py          Feature engineering (all four feature groups)
├── fusion.py            Score fusion layer
├── pipeline.py          End-to-end orchestrator + CLI
└── detectors/
    ├── __init__.py
    ├── base.py           Abstract BaseDetector
    ├── ueba.py           UEBA — Isolation Forest
    ├── process.py        Process — TF-IDF + Isolation Forest
    ├── lateral.py        Lateral movement — Isolation Forest + explain()
    └── temporal.py       Temporal — Gaussian Mixture Model
```

---

## Tuning Guide

| Goal | Parameter to adjust |
|------|---------------------|
| Fewer false positives | Raise `threshold` (e.g. 0.70–0.80) |
| More sensitivity | Lower `threshold` (0.50–0.60) |
| Noisier environments | Raise `contamination` (0.05–0.10) |
| Process drift is top priority | Increase `weights["process"]` in fusion |
| Only care about worst signal | Switch strategy to `"max"` |
| Require multi-signal corroboration | Switch strategy to `"geometric_mean"` |

---

## Dependencies

```
scikit-learn >= 1.3
pandas >= 2.0
numpy >= 1.24
scipy >= 1.11
```

Install: `pip install scikit-learn pandas numpy scipy`

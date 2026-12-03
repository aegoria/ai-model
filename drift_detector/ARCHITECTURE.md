# behavioral drift detection

design notes for the drift model that sits beside the primary scoring pipeline. it gives every event an anomaly score between 0 and 1 that says how far the event strays from the learned baseline. input is windows audit records as `.evtx` or ndjson, read by `parse_logs.py`.

> the live pipeline (`api_server.py`, `unified_engine.py`, `primary/`, `secondary/`) is described in the [repo readme](../README.md). this page covers the four detector drift model in `pipeline.py`.

---

## the problem

drift is not one signal. an attacker can change:

| what changes | example | drift type |
| :-- | :-- | :-- |
| **who** acts | a user logs on from a host they never used | ueba |
| **what** runs | powershell with `-EncodedCommand` spawned by `sc.exe` | process |
| **where** access flows | an auth hop a to b to c never seen before | lateral movement |
| **when** it happens | activity at 2 am from a nine to five account | temporal |

each lives in its own signal space. one model would miss the quiet ones or drown in noise, so there are **four detectors** and a fusion layer.

---

## flow

```mermaid
flowchart TB
    logs[(audit logs<br/>.json / .evtx)] --> parse[parse_logs.py<br/>dataframe]
    parse --> feat[features.py]
    feat -- 6 user features --> ueba[ueba<br/>isolation forest]
    feat -- 8 process features + tf idf --> proc[process<br/>tf idf + isolation forest]
    feat -- 6 graph features --> lat[lateral<br/>isolation forest]
    feat -- 9 time features --> temp[temporal<br/>gaussian mixture]
    ueba --> fuse[fusion.py]
    proc --> fuse
    lat --> fuse
    temp --> fuse
    fuse --> out[/anomaly_score, severity, is_anomaly,<br/>one score per detector/]
```

---

## detectors

### ueba &nbsp; `detectors/ueba.py`

| | |
| :-- | :-- |
| algorithm | isolation forest |
| features | `user_logon_rate_1h`, `user_failed_logon_1h`, `user_unique_hosts_1h`, `user_priv_use_1h`, `user_process_diversity`, `user_encoded` |
| catches | a single user's behavior shifting |

user stats are small numeric vectors where anomalies are rare. an isolation forest splits the space at random; points isolated in few splits are odd. no labels needed.

### process &nbsp; `detectors/process.py`

| | |
| :-- | :-- |
| algorithm | character 2 to 4 gram tf idf plus isolation forest |
| features | sparse tf idf plus 8 numeric features |
| catches | new command line patterns and living off the land abuse |

attackers can obfuscate tokens but rarely the character level shape, like the `-enc` in `-EncodedCommand` or the `iex` in `Invoke-Expression`. character grams see that without a keyword list. entropy flags base64 payloads, a parent-is-office flag catches the macro to shell pivot.

### lateral movement &nbsp; `detectors/lateral.py`

| | |
| :-- | :-- |
| algorithm | isolation forest on graph edge features |
| features | 6: fan out, in degree, edge novelty, privilege |
| catches | unusual auth paths and pivoting |

lateral movement is about relationships, so degree and new edge flags describe it without a graph database. `is_new_edge` alone catches pass the hash, where a credential reaches a host it never touched. `explain()` returns a readable reason per event, e.g. `new src to dst edge; high fan out (7 hosts/1h)`.

### temporal &nbsp; `detectors/temporal.py`

| | |
| :-- | :-- |
| algorithm | gaussian mixture, z score below 50 samples |
| features | 9, including `hour_sin` and `hour_cos` |
| catches | time of day and weekday shifts |

normal activity is multi modal: early check ins, core hours, a late burst. a mixture learns each cluster and scores events that fall between them. cyclical encoding keeps 23:59 next to 00:01.

---

## fusion &nbsp; `fusion.py`

| strategy | behavior | good for |
| :-- | :-- | :-- |
| `weighted_mean` | weighted average, the default | balanced, tunable |
| `max` | highest detector wins | recall |
| `softmax_weighted` | softmax over the weights | relative importance |
| `geometric_mean` | punishes single detector spikes | precision |

default weights: **process 0.35**, ueba 0.25, lateral 0.25, temporal 0.15. command lines are the most specific evidence, off hours activity alone is the noisiest.

| score | severity |
| :-- | :-- |
| 0.85 to 1.00 | <img src="https://img.shields.io/badge/-critical-ff9a6b?style=flat-square" alt="critical" /> |
| 0.65 to 0.85 | <img src="https://img.shields.io/badge/-high-e0623a?style=flat-square" alt="high" /> |
| 0.40 to 0.65 | <img src="https://img.shields.io/badge/-medium-a8553a?style=flat-square" alt="medium" /> |
| 0.00 to 0.40 | <img src="https://img.shields.io/badge/-low-6e4a3c?style=flat-square" alt="low" /> |

---

## modes

**transductive**: fit and score the same file, for forensics on one capture.

```python
pipeline = DriftDetectionPipeline()
result = pipeline.run("audit.json")
```

**incremental**: fit on a known good window, score live events, keep models between runs.

```python
pipeline.run_incremental(baseline_df, live_df)
pipeline.save_models("./models/")
pipeline.load_models("./models/")   # next run
```

---

## files

```
drift_detector/
  features.py        all four feature groups
  fusion.py          score fusion
  pipeline.py        drift pipeline and cli
  detectors/
    base.py          abstract detector
    ueba.py          isolation forest
    process.py       tf idf + isolation forest
    lateral.py       isolation forest + explain()
    temporal.py      gaussian mixture
```

---

## tuning

| goal | change |
| :-- | :-- |
| fewer false positives | raise `threshold` to 0.70 or 0.80 |
| more sensitivity | lower `threshold` to 0.50 or 0.60 |
| noisy environment | raise `contamination` to 0.05 or 0.10 |
| process drift matters most | raise `weights["process"]` |
| only the worst signal counts | strategy `"max"` |
| require agreement | strategy `"geometric_mean"` |

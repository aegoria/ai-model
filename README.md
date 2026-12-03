<div align="center">

# ai-model

**the analysis layer of [aegoria](https://github.com/aegoria)**

a second, learning pass over what the rust engine found, plus the orchestrator that runs the whole pipeline.

![python](https://img.shields.io/badge/python-3.10%2B-141412?style=flat-square&labelColor=0b0b0a)
![fastapi](https://img.shields.io/badge/api-fastapi-141412?style=flat-square&labelColor=0b0b0a)
![sklearn](https://img.shields.io/badge/ml-scikit--learn-141412?style=flat-square&labelColor=0b0b0a)
![mitre](https://img.shields.io/badge/mitre%20att%26ck-18%20rules-e0623a?style=flat-square&labelColor=0b0b0a)
![port](https://img.shields.io/badge/port-5001-141412?style=flat-square&labelColor=0b0b0a)

</div>

---

## what it does

the rust engine catches the clear cut patterns. this repo goes further, in three parts:

| part | what it does |
| :-- | :-- |
| **threat detection** | scores every event in real time with an isolation forest and an online one class svm, and checks it against 18 deterministic mitre att&ck rules. alerts are deduplicated and correlated. |
| **model integrity** | a secondary model audits the primary one weekly with canary events, statistical tests and buffer inspection, to catch an attacker slowly feeding it poisoned data. |
| **orchestration** | `pipeline_orchestrator.py` drives the full pipeline across all three services and writes the final pdf. |

---

## the pipeline it runs

```mermaid
sequenceDiagram
    autonumber
    participant o as orchestrator
    participant r as aegoria-rust :3000
    participant a as ai service :5001
    participant d as dashboard api :3001
    o->>r: get /health, a, d (preflight)
    o->>r: post /scan, get /report
    Note over o,r: no api? runs aegoria-rust demo instead
    o->>a: post /analyze (rust report)
    a-->>o: score, verdict, mitre, alerts
    o->>o: merge rust + ai
    o->>d: post /reports (x-aegoria-token)
    o->>o: reports/aegoria_final_report.pdf
```

---

## quick start

```bash
pip install -r requirements.txt
cp .env.example .env              # set AEGORIA_INGEST_TOKEN to the dashboard's value

# the ai service
python -m uvicorn drift_detector.api_server:app --port 5001

# the full pipeline, from this folder
python run_aegoria_demo.py --demo
```

| flag | effect |
| :-- | :-- |
| `--demo` | runs the rust demo binary on its bundled dataset, so no live logs or rust api are needed (build it once with `cargo build`) |
| `--skip-scan` | reads the last rust report without starting a new scan |
| `--report-file path.json` | analyzes a saved rust report instead of calling the engine |
| `--rust-url`, `--ai-url`, `--dashboard-url` | point at services elsewhere |
| `--pdf-output path.pdf` | write the pdf somewhere else |

the orchestrator expects the repos side by side (`aegoria-rust` next to `ai-model`). if the dashboard is down or the token is wrong it says so and still writes the pdf.

---

## configuration

the orchestrator reads environment variables, or a `.env` file in this folder. real environment variables win.

| variable | default | meaning |
| :-- | :-- | :-- |
| `AEGORIA_RUST_URL` | `http://localhost:3000` | rust engine |
| `AEGORIA_AI_URL` | `http://localhost:5001` | ai service |
| `AEGORIA_DASHBOARD_URL` | `http://localhost:3001` | dashboard api |
| `AEGORIA_INGEST_TOKEN` | empty | shared secret, must match the dashboard backend |

---

## api

| method | path | does |
| :-: | :-- | :-- |
| `get` | `/health` | status, service name, model version |
| `post` | `/analyze` | takes a rust security report, returns the ai analysis |

`/analyze` accepts up to 20,000 timeline events (413 above that) and keeps unknown report fields, so the rust report can grow without breaking it.

<details>
<summary>response</summary>

```json
{
  "ai_threat_score": 0.78,
  "ai_threat_classification": "brute_force_attack",
  "confidence_score": 0.74,
  "primary_mitre_technique": "T1110",
  "explanation": "analyzed 255 telemetry events. 15 alert(s) generated...",
  "top_attack_vectors": ["brute_force_attack", "privilege_escalation"],
  "alerts": ["..."],
  "model_version": "1.0.0"
}
```

</details>

---

## direct use

```bash
python drift_detector/unified_engine.py --daily logs/sample.json   # score one log file
python drift_detector/unified_engine.py --weekly                   # run the integrity audit
python drift_detector/unified_engine.py --alerts --severity high   # list alerts
python drift_detector/unified_engine.py --status                   # model health
```

the service keeps model state in `drift_detector/primary_health/`, `drift_detector/scored_output/` and `drift_detector/alerts.jsonl` (the cli uses the same names in the current folder, or `--health-dir`, `--output-dir`, `--alert-path`). all of it is rebuilt on first run and ignored by git. alerts are deduplicated across runs, so stop the service and delete them for a clean slate.

---

## layout

| file | role |
| :-- | :-- |
| `run_aegoria_demo.py` | entry point for the full pipeline |
| `drift_detector/pipeline_orchestrator.py` | the pipeline steps, preflight and merge |
| `drift_detector/api_server.py` | fastapi service |
| `drift_detector/rust_adapter.py` | maps rust telemetry fields to model features |
| `drift_detector/unified_engine.py` | runs primary and secondary models, plus its own cli |
| `drift_detector/primary/realtime_scorer.py` | two layer ml scoring, 29 features per event |
| `drift_detector/primary/rule_engine.py` | the 18 mitre att&ck rules |
| `drift_detector/primary/alert_generator.py` | alert creation, dedup and correlation |
| `drift_detector/secondary/poison_detector.py` | weekly integrity audit, 4 independent tests |
| `drift_detector/report_pdf.py` | the pdf report |
| `drift_detector/pipeline.py` | standalone four detector drift model, see [architecture](drift_detector/ARCHITECTURE.md) |

---

## stack

python, fastapi, scikit-learn, pandas, numpy, scipy, httpx, reportlab. online learning updates the model on every event.

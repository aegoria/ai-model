# ai-model

the machine learning part of [aegoria](https://github.com/aegoria). it takes the report produced by [aegoria-rust](https://github.com/aegoria/aegoria-rust), scores each event, checks it against a set of detection rules, and returns a verdict with alerts. this repo also contains the script that runs the whole pipeline end to end.

## what's in here

**event scoring.** every event becomes a 29 value feature vector and is scored by two models: an isolation forest and an online one class svm that keeps learning as events come in. a rule engine with 18 mitre att&ck based rules runs alongside them, and alerts are raised when either side is confident enough. repeated alerts are merged.

**model integrity check.** an online model can be slowly pushed off course by someone feeding it crafted events. a second model runs weekly and looks for signs of that, using canary events and a few statistical tests on what the primary model has learned.

**the pipeline script.** `run_aegoria_demo.py` asks the rust engine for a report, sends it to the ai service, merges the two results, stores the outcome in the dashboard and writes a pdf.

## setup

python 3.10 or newer.

```bash
pip install -r requirements.txt
cp .env.example .env
```

in `.env`, set `AEGORIA_INGEST_TOKEN` to the same value the dashboard backend uses. without it the dashboard will refuse the report (the pdf is still written).

## running

start the ai service:

```bash
python -m uvicorn drift_detector.api_server:app --port 5001
```

then run the pipeline from this folder:

```bash
python run_aegoria_demo.py --demo
```

`--demo` runs the rust engine's demo command directly on its sample logs, so the rust api doesn't need to be up. it does need the rust binary to be built once (`cargo build` in `aegoria-rust`), and it expects `aegoria-rust` to sit next to this folder.

other options:

| option | what it does |
| :-- | :-- |
| `--skip-scan` | use the rust engine's last report instead of starting a new scan |
| `--report-file report.json` | analyze a report saved earlier |
| `--rust-url`, `--ai-url`, `--dashboard-url` | use services running somewhere else |
| `--pdf-output file.pdf` | write the pdf somewhere other than `reports/` |

the script checks each service first and tells you which ones are down. if the dashboard is unreachable it carries on and still produces the pdf.

## configuration

read from the environment or from `.env` in this folder (the environment takes priority):

| variable | default |
| :-- | :-- |
| `AEGORIA_RUST_URL` | `http://localhost:3000` |
| `AEGORIA_AI_URL` | `http://localhost:5001` |
| `AEGORIA_DASHBOARD_URL` | `http://localhost:3001` |
| `AEGORIA_INGEST_TOKEN` | not set |

## the api

`GET /health` returns the service name and model version.

`POST /analyze` takes a rust report and returns something like:

```json
{
  "ai_threat_score": 0.78,
  "ai_threat_classification": "brute_force_attack",
  "confidence_score": 0.74,
  "primary_mitre_technique": "T1110",
  "explanation": "analyzed 255 telemetry events. 15 alert(s) generated...",
  "top_attack_vectors": ["brute_force_attack", "privilege_escalation"],
  "alerts": [],
  "model_version": "1.0.0"
}
```

reports with more than 20,000 timeline events are rejected with a 413.

## using the engine on its own

```bash
python drift_detector/unified_engine.py --daily logs/sample.json
python drift_detector/unified_engine.py --weekly
python drift_detector/unified_engine.py --alerts --severity high
python drift_detector/unified_engine.py --status
```

## model state

the service saves what it has learned in `drift_detector/primary_health/`, `drift_detector/scored_output/` and `drift_detector/alerts.jsonl`. these are created on first run and are not committed. because alerts are deduplicated across runs, running the same report twice gives no new alerts the second time. to start fresh, stop the service and delete those three.

## files worth knowing

| file | purpose |
| :-- | :-- |
| `run_aegoria_demo.py` | entry point for the full pipeline |
| `drift_detector/pipeline_orchestrator.py` | the pipeline steps |
| `drift_detector/api_server.py` | the fastapi service |
| `drift_detector/rust_adapter.py` | converts rust events into model input |
| `drift_detector/unified_engine.py` | ties the primary and secondary models together |
| `drift_detector/primary/` | scorer, rule engine, alert handling |
| `drift_detector/secondary/poison_detector.py` | the weekly integrity check |
| `drift_detector/report_pdf.py` | pdf output |

`drift_detector/pipeline.py` is a separate drift model built from four smaller detectors, used by `batch_runner.py` and `baseline_profiler.py` for offline analysis of windows audit logs. the live service doesn't use it. [architecture.md](drift_detector/ARCHITECTURE.md) describes how it works.

## limitations

the models start untrained and learn from what they see, so the first runs are noisy. the rules and features were tuned on our sample data, not on real production logs.

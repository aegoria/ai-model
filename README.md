# ai-model

the AI analysis layer of aegoria. this is where telemetry reports from the rust engine get a second pass through machine learning models, rule engines, and integrity checks.

the rust engine catches the obvious stuff — brute force patterns, known-bad processes, privilege escalation chains. this repository goes deeper. it scores individual events with online ML models, evaluates them against 18 MITRE ATT&CK rules, and even audits its own models weekly to detect adversarial poisoning.

---

## what this does

two things, really:

**1. threat detection** — a primary model that scores every event in real time using an isolation forest and an online SVM, combined with a deterministic rule engine covering 18 MITRE ATT&CK techniques.

**2. model integrity** — a secondary model that runs weekly to check whether the primary model has been compromised. it uses canary events, statistical tests, and buffer inspection to detect if an attacker has been feeding the model poisoned data to desensitize it.

on top of that, this repo contains the **pipeline orchestrator** that ties the entire aegoria system together, and a **PDF report generator** for producing final deliverables.

---

## how it fits into aegoria

the ai-model sits in the middle of the pipeline:

```
rust engine (port 3000)
  → SecurityReport JSON
  → ai-model API (port 5001)
  → AI-enriched analysis
  → dashboard backend (port 3001)
  → PDF report
```

it receives the rust engine's `SecurityReport`, converts the telemetry events into a format the ML models understand, processes them, and returns enriched results — threat scores, classifications, MITRE technique mappings, and human-readable explanations.

the pipeline orchestrator (`pipeline_orchestrator.py`) is the script that actually calls all three services in sequence and produces the final output.

---

## key components

| file | what it does |
|---|---|
| `drift_detector/api_server.py` | FastAPI service exposing `POST /analyze` |
| `drift_detector/rust_adapter.py` | translates rust telemetry fields into ai-model format |
| `drift_detector/unified_engine.py` | orchestrates primary + secondary models |
| `drift_detector/pipeline_orchestrator.py` | coordinates the full aegoria pipeline end-to-end |
| `drift_detector/report_pdf.py` | generates the final PDF security report |
| `drift_detector/primary/realtime_scorer.py` | two-layer ML scoring (isolation forest + SGD one-class SVM) |
| `drift_detector/primary/rule_engine.py` | 18 deterministic MITRE ATT&CK detection rules |
| `drift_detector/primary/alert_generator.py` | alert creation, deduplication, and correlation |
| `drift_detector/secondary/poison_detector.py` | weekly model integrity audit (4 independent tests) |

---

## quick start

```bash
# install dependencies
pip install -r requirements.txt

# start the AI analysis service
python3 -m uvicorn drift_detector.api_server:app --port 5001

# run the full pipeline (requires rust engine + dashboard to be running)
python3 run_aegoria_demo.py --demo

# run just the AI engine directly on a log file
python3 drift_detector/unified_engine.py --daily logs/sample.json

# check model status
python3 drift_detector/unified_engine.py --status
```

---

## AI output format

when you hit `POST /analyze` with a rust SecurityReport, you get back:

```json
{
  "ai_threat_score": 0.858,
  "ai_threat_classification": "brute_force_attack",
  "confidence_score": 0.71,
  "primary_mitre_technique": "T1110",
  "explanation": "analyzed 715 telemetry events. 66 alerts generated...",
  "top_attack_vectors": ["brute_force_attack", "privilege_escalation"],
  "alerts": [...],
  "model_version": "1.0.0"
}
```

---

## tech

- Python, FastAPI, scikit-learn, pandas, scipy
- 29-dimensional feature vectors per event
- 18 MITRE ATT&CK detection rules
- online learning (model updates on every event)
- weekly adversarial poisoning detection with 4 independent statistical tests
- PDF generation with reportlab

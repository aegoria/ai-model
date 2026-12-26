## ai-model

the machine learning part of [aegoria](https://github.com/aegoria). it takes the report produced by [aegoria-rust](https://github.com/aegoria/aegoria-rust), scores each event, checks it against a set of detection rules, and returns a verdict with alerts. this repo also contains the script that runs the whole pipeline end to end.

new here? [WALKTHROUGH.md](WALKTHROUGH.md) explains it step by step, starting with how to run it. [list-of-features.md](list-of-features.md) lists everything it can do.

## what's in here

**a second opinion.** the rust engine knows attack patterns, so it can say what happened. the models here know what is normal on this system, so they can say how unusual it was. every finding of the engine becomes an alert with both views, and events the models find strange although no rule matched become alerts of their own.

**event scoring.** every event becomes 29 numbers (kind of event, command line, time, what is new, how busy it is) and is judged by three layers: an isolation forest, a one class svm that keeps learning, and a plain measure of how far the strangest values are from their usual level. the third one matters: a value that was always zero in training gives the other two nothing to compare with. each score comes with its reasons, like "suspicious words" or "new user on this host". nothing leaves your machine, there is no external api.

**rules.** 20 mitre att&ck based rules, mostly for windows events. they catch what the engine, which reads linux logs, has no rule for.

**it doesn't learn from attacks.** an online model can be pushed off course by feeding it crafted events until they look normal. evidence of findings and everything a rule objects to is judged but never learned. as a second line of defence the model has to recognize 15 known attacks after every training, and when its last 20 results are too low together it stops learning and goes back to an older copy of itself. that noticed it every time we mixed those 15 into what it learned, from one event in twenty on. a slower teacher, or one with other attacks, can stay unnoticed. [the numbers](drift_detector/ARCHITECTURE.md#can-the-live-model-be-taught).

**the pipeline script.** `run_aegoria_demo.py` connects the three services, once or continuously.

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

then, from this folder:

```bash
python run_aegoria_demo.py --demo     # sample logs, once
python run_aegoria_demo.py            # scan the engine's configured logs, once
python run_aegoria_demo.py --watch    # follow them live until you press ctrl c
```

`--demo` runs the engine's binary directly, so its api doesn't need to be up. build it once with `cargo build --release` and keep `aegoria-rust` next to this folder, or point `AEGORIA_RUST_BIN` at it.

`--watch` waits for the engine to see something new, analyzes it and updates the same live report in the dashboard, usually within a second. it survives restarts of the other services: an update only counts as done once the dashboard has stored it.

| option | what it does |
| :-- | :-- |
| `--skip-scan` | use the engine's last report instead of starting a new scan |
| `--report-file report.json` | analyze a report saved earlier |
| `--logs file... [--year 2014] [--source name]` | analyze log files from another machine. the model does not learn from them, and the dashboard shows them under the source name |
| `--rust-url`, `--ai-url`, `--dashboard-url` | use services running somewhere else |
| `--pdf-output file.pdf`, `--no-pdf` | write the pdf somewhere other than `reports/`, or not at all |

if the dashboard is unreachable a single run carries on and still produces the pdf. [here is an example](reports/aegoria_final_report.pdf).

## configuration

read from the environment or from `.env` in this folder (the environment takes priority):

| variable | default |
| :-- | :-- |
| `AEGORIA_RUST_URL` | `http://localhost:3000` |
| `AEGORIA_AI_URL` | `http://localhost:5001` |
| `AEGORIA_DASHBOARD_URL` | `http://localhost:3001` |
| `AEGORIA_INGEST_TOKEN` | not set. what the dashboard asks for |
| `AEGORIA_SERVICE_TOKEN` | not set. what this service asks for, and sends to the engine |
| `AEGORIA_RUST_BIN` | the newest build in `../aegoria-rust/target` |
| `AEGORIA_AI_STATE` | `drift_detector/`, where the service keeps what it learned |

## the api

| endpoint | what it does |
| :-- | :-- |
| `GET /health` | version, and whether the model is `ready` or still `learning` |
| `POST /analyze` | takes a rust report, returns the analysis |
| `GET /model/status` | what the model has seen, how its last tests went, whether it is stopped, recent audits |
| `POST /model/audit` | check the model for tampering now |

`POST /analyze` returns, shortened:

```json
{
  "ai_threat_score": 0.95,
  "ai_threat_classification": "privilege_escalation",
  "confidence_score": 0.95,
  "explanation": "262 events checked. 5 incidents found, the most serious is: host takeover on web-prod-01 ...",
  "alerts": [
    {
      "alert_id": "0b0f...",
      "source": "ENGINE",
      "severity": "CRITICAL",
      "title": "backup gained elevated privileges on web-prod-01",
      "final_score": 0.95,
      "model_agrees": true,
      "reasons": [{ "feature": "suspicious words", "direction": "higher", "deviation": 10.0 }],
      "finding_id": "...",
      "event_ids": ["..."]
    }
  ],
  "incidents": [{ "incident_id": "...", "ai_score": 0.95, "model_agrees": true, "unusual_events": 3 }]
}
```

`source` is `ENGINE` for findings of the rust engine, `RULE` for rules in this repo and `MODEL` for events only the model objected to. sending the same report again gives the same alerts with the same ids, and teaches the model nothing new. reports with more than 20,000 timeline events, or over 32 mb, are rejected with a 413.

### who can call it

whoever can send this service reports can teach it what is normal. so out of the box it only answers programs on the same machine, and not web pages open in that machine's browser. to use it from other machines or containers, set `AEGORIA_SERVICE_TOKEN` to a long random value, the same one for the engine, this service and the dashboard. from then on everything but `/health` needs it as `Authorization: Bearer <token>`.

## using the engine on its own

```bash
python drift_detector/unified_engine.py --daily logs/sample.json
python drift_detector/unified_engine.py --weekly
python drift_detector/unified_engine.py --alerts --severity high
python drift_detector/unified_engine.py --status
```

## model state

the service keeps what it has learned in `drift_detector/primary_health/`, or under `AEGORIA_AI_STATE`. it is created on the first run and not committed. to start fresh, stop the service and delete that folder.

| file | what is in it |
| :-- | :-- |
| `live_model.json` | the rows of numbers the models were trained on, not the models. they are trained again when the service starts, which takes less than a second and gives the same scores to the last digit |
| `snapshot_*.json` | up to four older copies, one a week, only taken when the model has just passed its test |
| `reference_model.json` | a copy from its first good day, for the audit to compare with |
| `poison_audit_log.jsonl` | the results of the audits. `GET /model/status` shows the last five |

a model that was stopped keeps scoring, and learns again at the next audit, a week later. if there was no older copy to go back to it stays stopped, and deleting the folder is the way out.

**coming from an earlier version:** it kept python pickles (`*.pkl`), and opening one of those runs whatever code is in it. they are never opened any more. the service says so when it finds some, and the model learns again: it judges nothing until it has seen 50 events, and rules and findings work meanwhile. the old files are left where they are, delete them when you like.

## tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

they check, among other things, that normal traffic stays quiet, known attacks stand out, scoring never changes the model by accident, and a poisoned model is caught. `tests/make_fixture.py` refreshes the sample report after a change in the engine.

## files worth knowing

| file | purpose |
| :-- | :-- |
| `run_aegoria_demo.py` | entry point for the full pipeline |
| `drift_detector/pipeline_orchestrator.py` | the pipeline steps |
| `drift_detector/api_server.py` | the fastapi service |
| `drift_detector/analysis.py` | combines the engine's findings with the models' view |
| `drift_detector/rust_adapter.py` | converts rust events into model input |
| `drift_detector/unified_engine.py` | the model, the rules and the alerts together, also for use on log files |
| `drift_detector/storage.py` | what is kept on disk |
| `drift_detector/primary/` | the scorer, its self test, the rules, the alerts |
| `drift_detector/secondary/poison_detector.py` | the audit: was the model tampered with? |
| `drift_detector/report_pdf.py` | pdf output |

`drift_detector/pipeline.py` is a separate drift model built from four smaller detectors, for windows audit logs on disk. `batch_runner.py` scores a day against the ones before it, `long_term_monitor.py` finds accounts that change slowly. the live service doesn't use any of it. [architecture.md](drift_detector/ARCHITECTURE.md) describes how it works and how to run it.

## limitations

the model needs 50 events before it judges anything, and a few hundred before its idea of normal is worth much. if the system is already compromised when it starts, part of the attack may look normal to it, which is why findings of the rules never depend on the model. the rules and features were tuned on our sample data, not on real production logs.

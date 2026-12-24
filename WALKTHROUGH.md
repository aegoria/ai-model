created, written and tested by **Anshuman Krishna YADAV** and **Orlando KODJO**.

## ai-model walkthrough

the second opinion of aegoria. the rust engine knows what attacks look like. this part knows what is **normal** on your machine, and says how unusual each event is. it also runs the pipeline that connects everything.

## 1. run it

```bash
pip install -r requirements.txt
cp .env.example .env                                         # set AEGORIA_INGEST_TOKEN
python -m uvicorn drift_detector.api_server:app --port 5001  # the ai service
python run_aegoria_demo.py --demo                            # sample logs, through everything, once
python run_aegoria_demo.py --watch                           # follow the logs live
python -m pytest                                             # the tests
```

to run it together with the engine and the dashboard, use `./aegoria up` from the [organization repo](https://github.com/aegoria/.github).

## 2. why a second opinion

rules are good at what someone wrote a rule for. they miss everything else. a model that learned what this machine usually does can notice what is new or strange, even without a rule.

| | rules (rust engine) | model (this repo) |
| :-- | :-- | :-- |
| knows | attack patterns | what is normal here |
| good at | saying exactly what happened | noticing something new |
| weak at | anything without a rule | saying what it means |
| result | findings and incidents | a score and reasons for every event |

every finding of the engine becomes an alert that shows both views. events the model finds strange, although no rule matched, become alerts of their own.

## 3. what happens to a report

```mermaid
flowchart LR
    report[report from<br/>the rust engine] --> features[29 numbers<br/>per event]
    features --> forest[isolation forest]
    features --> svm[one class svm<br/>keeps learning]
    features --> distance[distance from<br/>the usual level]
    forest --> fuse[combined score<br/>with reasons]
    svm --> fuse
    distance --> fuse
    rules[20 att&ck rules] --> fuse
    fuse --> alerts[alerts and an<br/>opinion per incident]
```

1. **every event becomes 29 numbers**: what kind of event it is, the command line, the time of day, whether the user or program is new, how busy things are. (`drift_detector/rust_adapter.py`, `features.py`)
2. **three models judge it**, each in its own way:
   - an **isolation forest** finds values that are easy to separate from the rest
   - a **one class svm** draws a border around normal, and keeps learning
   - a plain **distance** measure: how far the strangest value is from its usual level. this one matters when something was always zero before, because the other two have nothing to compare with
3. **20 rules** based on att&ck add what the engine has no rule for, mostly windows events.
4. **the scores are combined** into one, with **reasons** a person can read, like "suspicious words" or "new user on this host". (`fusion.py`, `analysis.py`)
5. **each incident gets an opinion**: does the model agree with the rules, and how many of its events looked unusual.

## 4. how it is kept from learning attacks

a model that keeps learning can be attacked: feed it crafted events slowly, until the attack looks normal. so:

| protection | how |
| :-- | :-- |
| never learn from attacks | events that are proof of a finding, or that a rule objects to, are judged but never learned |
| never learn from imports | logs from other machines (`--logs`) are only judged, so a strange server cannot change what is normal here |
| test itself | after every training the model has to recognize 15 known attacks (`primary/model_health.py`). a weekly audit also looks at how that changes over days (`secondary/poison_detector.py`) |
| go back | when its last 20 results are too low together, it stops learning for a week and an older copy takes its place |
| keep no code on disk | what it learned is saved as plain numbers in json, so nobody can plant code in the saved model (`storage.py`) |

## 5. the pipeline script

`run_aegoria_demo.py` connects the three services. one run does this:

```mermaid
sequenceDiagram
    participant P as pipeline
    participant R as rust engine
    participant A as ai service
    participant D as dashboard
    P->>R: scan the logs
    R-->>P: report
    P->>A: analyze it
    A-->>P: scores, alerts, opinions
    P->>D: store the merged report
    P->>P: write the pdf
```

| option | what it does |
| :-- | :-- |
| `--demo` | the engine's sample logs, the engine's api need not run |
| `--watch` | stay running and follow the logs, updates within a second |
| `--logs file... --year 2014 --source name` | logs from another machine, kept apart in the dashboard |
| `--no-pdf` | skip the pdf |

## 6. the api

| endpoint | does |
| :-- | :-- |
| `GET /health` | version, and whether the model is ready or still learning |
| `POST /analyze` | takes a rust report, returns the analysis. `?learn=false` for imports |
| `GET /model/status` | what the model has seen, how its last tests went, whether it is stopped |
| `POST /model/audit` | run the weekly audit of the model now |

nothing leaves your machine. there is no outside ai service and no api key. only programs on the same machine get an answer, or whoever knows `AEGORIA_SERVICE_TOKEN` once that is set.

## 7. explaining it in one minute

1. the engine finds what it was told to look for. this part finds what is different.
2. every event becomes a row of numbers, and three different models score it.
3. the score always comes with reasons, so a person can check it.
4. it learns as it goes, but not from what the engine or a rule calls an attack. and it keeps testing itself, so that being pushed off course gets noticed.
5. the pipeline script is the glue: engine, model, dashboard, pdf.

## 8. files worth knowing

```
run_aegoria_demo.py                    start here: the whole pipeline
drift_detector/
  pipeline_orchestrator.py             the steps of one run, and watch mode
  api_server.py                        the fastapi service on port 5001
  analysis.py                          joins the engine's findings with the models' view
  rust_adapter.py, features.py         events to 29 numbers
  unified_engine.py                    the models together
  primary/                             scorer, self test, rules, alerts
  secondary/poison_detector.py         was the model tampered with?
  report_pdf.py                        the pdf
tests/                                 start with test_analysis.py
```

`drift_detector/pipeline.py` and the files around it are an older, separate model for windows audit logs. the live service does not use it. [ARCHITECTURE.md](drift_detector/ARCHITECTURE.md) explains it.

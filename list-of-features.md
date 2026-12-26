## list of features

everything the ai-model repo does, grouped by topic. for how it works step by step, see [WALKTHROUGH.md](WALKTHROUGH.md).

## a second opinion on every finding

- the rust engine says what happened. the model here says how unusual it was for this system
- every finding of the engine becomes an alert that carries both views
- events the model finds strange, even though no rule matched, become alerts of their own
- each alert says where it came from: the engine, a rule in this repo, or the model alone
- each score comes with plain reasons, like "suspicious words" or "new user on this host"
- the answer includes a verdict for the whole report, a score, a confidence and a short written explanation

## how events are scored

- every event becomes 29 numbers: what kind of event it is, its command line, the time, what is new, and how busy things are
- three layers judge those numbers:
  - an isolation forest
  - a one class svm that keeps learning as new events arrive
  - a simple measure of how far the strangest values are from their usual level
- the third layer catches values that were always zero in training, which the other two cannot compare with
- the model waits for 50 events before it judges anything

## 20 extra rules

these are based on mitre att&ck and mostly cover windows events, which the engine does not read.

### execution

- powershell with an encoded command
- powershell downloading and running code
- mshta, certutil decoding, regsvr32 and rundll32 used in suspicious ways
- wmic starting processes on other machines
- office programs starting a shell
- bitsadmin transfers

### persistence

- new scheduled tasks
- changed service paths
- registry run keys

### credentials and privileges

- logons with special privileges
- logons with explicit credentials
- attempts to read lsass memory
- the word mimikatz anywhere
- bursts of failed logins

### discovery and cover up

- listing users and groups with `net`
- network share access
- cleared audit logs

## protection against being fooled

- an online model can be pushed off course by feeding it crafted events until they look normal
- so evidence of findings, and anything a rule objects to, is judged but never learned from
- the model is tested on 15 known attacks after every training. when the last 20 results are too low together it stops learning and goes back to an older copy
- a weekly audit also compares days and weeks, and the model with a copy from its first good day, and says when that is worth a look
- a stopped model keeps scoring, and learns again a week later
- `POST /model/audit` runs that audit whenever you want
- logs imported from other machines are analyzed but never learned from

## the pipeline

`run_aegoria_demo.py` connects the engine, this service and the dashboard.

- `--demo` runs the sample logs once, using the engine's binary directly
- with no option it scans the engine's configured logs once
- `--watch` follows the logs live and updates the same live report in the dashboard, usually within a second
- `--watch` survives restarts of the other services: an update only counts once the dashboard has stored it
- `--logs file... --source name` analyzes logs from another machine and tags them with a name
- `--year` sets the year for old logs that do not say it
- `--skip-scan` and `--report-file` reuse a report instead of scanning again
- every run writes a pdf report, and still does if the dashboard is unreachable

## the api

- `GET /health` says whether the model is ready or still learning
- `POST /analyze` takes a report from the engine and returns the analysis
- `GET /model/status` shows what the model has seen, how its last tests went, whether it is stopped, and recent audits
- `POST /model/audit` checks the model for tampering now
- sending the same report twice gives the same alerts with the same ids, and teaches the model nothing new
- very large reports are refused instead of slowing everything down

## offline tools

- `unified_engine.py` runs daily and weekly checks, lists alerts by severity and shows the status, without the api
- a separate drift model built from four smaller detectors analyzes windows audit logs offline
  - `batch_runner.py` stores logs by day and scores each day against the ones before it
  - `baseline_profiler.py` and `long_term_monitor.py` find accounts whose habits change slowly

## safety and privacy

- nothing leaves your machine, there is no external api and no api key
- the service only answers this machine, and not the web pages open in its browser. with `AEGORIA_SERVICE_TOKEN` it answers whoever sends the token
- the dashboard only accepts reports that carry the shared token
- what the model learned stays in a local folder, and deleting it starts fresh
- it is kept as plain numbers in json. nothing in that folder can run code when the service opens it

## tests

- the tests check that normal traffic stays quiet, known attacks stand out, scoring never changes the model by accident, and a poisoned model is caught
- they run on python 3.10 and 3.13 on every pull request
- `tests/make_fixture.py` refreshes the sample report after a change in the engine

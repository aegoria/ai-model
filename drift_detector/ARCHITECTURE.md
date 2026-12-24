## drift model design

notes on the drift model in `pipeline.py`. it gives each windows audit event a score between 0 and 1 for how far it is from the normal behaviour seen so far. input is `.evtx` or newline delimited json, loaded by `parse_logs.py`.

this is separate from the live scoring path (`api_server.py`, `analysis.py`, `unified_engine.py`, `primary/`, `secondary/`), which the main [readme](../README.md) covers.

## why four detectors

"behaviour changed" can mean very different things. a user might log on from a machine they've never used. a strange command line might appear, like powershell with `-EncodedCommand` started by `sc.exe`. a login might hop between hosts in a path nobody has taken before. or an account that only works office hours might suddenly be active at 2 am.

those are different kinds of signal, and one model trained on all of them tends to either miss the subtle ones or flag everything. so there is one detector per kind, and their scores are combined at the end.

```mermaid
flowchart TB
    logs[(audit logs)] --> parse[parse_logs.py]
    parse --> feat[features.py]
    feat --> ueba[user behaviour]
    feat --> proc[process]
    feat --> lat[lateral movement]
    feat --> temp[time of day]
    ueba --> fuse[fusion.py]
    proc --> fuse
    lat --> fuse
    temp --> fuse
    fuse --> out[score per event]
```

## the detectors

**user behaviour** (`detectors/ueba.py`) uses an isolation forest on six rolling per user statistics: logon rate, failed logons, distinct hosts, privilege use, process diversity and encoded command use. the data is low dimensional and anomalies are rare, which suits an isolation forest, and it needs no labels.

**process** (`detectors/process.py`) combines tf idf over character 2 to 4 grams of the command line with eight numeric features, then runs an isolation forest. character grams pick up things like `-enc` or `iex` even when an attacker changes the surrounding tokens. the numeric features include entropy, which catches base64 payloads, and whether the parent process is an office application.

**lateral movement** (`detectors/lateral.py`) looks at authentication as a graph: how many hosts a source reaches, how many sources reach a host, and whether a given source to destination edge is new. a credential suddenly used on a host it has never touched shows up clearly as a new edge.

**time of day** (`detectors/temporal.py`) fits a gaussian mixture on eight time features. normal activity usually has several peaks (morning, core hours, maybe late evening), and a mixture can learn each one. hour of day is encoded with sine and cosine so 23:59 and 00:01 count as close. with fewer than 50 samples it falls back to a z score.

## combining scores

`fusion.py` supports four ways to combine the detector scores: a weighted mean (the default), the maximum, softmax weighted, and a geometric mean. the maximum favours recall; the geometric mean only scores high when several detectors agree.

the default weights are 0.35 for process, 0.25 each for user behaviour and lateral movement, and 0.15 for time of day. command lines are the most specific evidence we have, and unusual hours on their own are the noisiest.

scores map to severities as follows: 0.85 and above is critical, 0.65 to 0.85 high, 0.40 to 0.65 medium, and anything lower is low.

each detector's scores are relative to the events scored together: the strangest one gets a 1, even on a day when nothing happened. so read the result as an order, not as an alarm.

## usage

look back at a single capture, fitting and scoring on the same data:

```bash
python pipeline.py audit.json
```

or store logs day by day and score each day against the ones before it:

```bash
python batch_runner.py --ingest logs/2026-12-01.json logs/2026-12-02.json
python batch_runner.py --ingest logs/today.json                      # learns from the last 7 days
python batch_runner.py --score-only other.json --use-saved-models    # what was learned last time
```

what a detector learned is saved as the rows it was fitted on, in `models/*.json`, and fitted again when it is loaded. pickles of earlier versions are not opened, because opening one can run code.

## slow changes

an account that changes a little every day never has a strange event. for that there is a second way through the same stored logs:

```bash
python baseline_profiler.py --until 2026-12-01    # what each account usually does
python long_term_monitor.py --reprocess-all       # every stored day against that
python long_term_monitor.py                       # from cron, once a day
python long_term_monitor.py --show-entity wardog
```

`drift_comparator.py` compares hours, weekdays, kinds of event, numbers and names with the profile and gives a score from 0 to 1. the monitor writes it to `drift_ledger.csv` and looks for scores that keep rising, jump, or stay high.

## tuning

- too many false positives: raise `threshold` to around 0.70 to 0.80
- missing things: lower it to 0.50 to 0.60
- noisy environment: raise `contamination` to 0.05 to 0.10
- to care mostly about command lines, increase `weights["process"]`
- to react to the single worst signal, use the `"max"` strategy; to require agreement, use `"geometric_mean"`

## files

```
features.py        feature engineering for all four detectors
fusion.py          score combination
pipeline.py        the pipeline and its command line
detectors/
  base.py          fitting, scoring, saving and loading
  forest.py        the isolation forest three of them use
  ueba.py
  process.py
  lateral.py
  temporal.py
parse_logs.py      reads .evtx and json
log_store.py       events on disk, one csv per day
batch_runner.py    store, learn, score
baseline_profiler.py, drift_comparator.py, long_term_monitor.py    slow changes
```

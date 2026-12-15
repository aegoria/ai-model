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

**lateral movement** (`detectors/lateral.py`) looks at authentication as a graph: how many hosts a source reaches, how many sources reach a host, and whether a given source to destination edge is new. a credential suddenly used on a host it has never touched shows up clearly as a new edge. `explain()` returns a short reason for each flagged event.

**time of day** (`detectors/temporal.py`) fits a gaussian mixture on nine time features. normal activity usually has several peaks (morning, core hours, maybe late evening), and a mixture can learn each one. hour of day is encoded with sine and cosine so 23:59 and 00:01 count as close. with fewer than 50 samples it falls back to a z score.

## combining scores

`fusion.py` supports four ways to combine the detector scores: a weighted mean (the default), the maximum, softmax weighted, and a geometric mean. the maximum favours recall; the geometric mean only scores high when several detectors agree.

the default weights are 0.35 for process, 0.25 each for user behaviour and lateral movement, and 0.15 for time of day. command lines are the most specific evidence we have, and unusual hours on their own are the noisiest.

scores map to severities as follows: 0.85 and above is critical, 0.65 to 0.85 high, 0.40 to 0.65 medium, and anything lower is low.

## usage

score a single file, fitting and scoring on the same data (useful for looking back at one capture):

```python
pipeline = DriftDetectionPipeline()
result = pipeline.run("audit.json")
```

or fit on a period you trust and score newer events, saving the models in between:

```python
pipeline.run_incremental(baseline_df, live_df)
pipeline.save_models("./models/")
pipeline.load_models("./models/")
```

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
  base.py          shared detector interface
  ueba.py
  process.py
  lateral.py
  temporal.py
```

## drift model design

notes on the drift model in `pipeline.py`. it gives each windows audit event a score between 0 and 1 for how far it is from the normal behaviour seen so far. input is `.evtx` or newline delimited json, loaded by `parse_logs.py`.

this is separate from the live scoring path (`api_server.py`, `analysis.py`, `unified_engine.py`, `primary/`, `secondary/`), which the main [readme](../README.md) covers. only the last part of these notes is about the live model: [how it is kept from being taught](#can-the-live-model-be-taught), with the measurements behind it.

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

## can the live model be taught?

the live model learns all the time, so whoever decides what it sees could feed it attacks, a few at a time, until they look normal. the evidence of findings and whatever a rule objects to is never learned, but somebody may find a way around that. so after every training, which is every 200 learned events, the model has to score 15 known attacks. it never learns from them.

what to do with the result was decided by measuring it on three logs: three made up people at work (9,000 events), the auth.log of a real server ([secrepo](https://www.secrepo.com), 24,765 learned events) and the ssh log of a real server where strangers guess passwords around the clock ([loghub](https://github.com/logpai/loghub), 218,628). each was learned as it is, and once more with the known attacks mixed in from the middle on.

**one bad result means nothing.** a model that learned an untouched log has blind spells too, and comes out of them by itself. one that is being taught does not. so the last 20 results count together: when their average falls under 0.40 the model stops learning and an older copy takes its place. this is how low it got without anybody touching it, over two runs that split the logs differently:

| untouched log | trainings | lowest result | lowest average of 20 |
| :-- | --: | --: | --: |
| people | 116 | 0.54 | 0.62 |
| real server | 193 | 0.36 | 0.59 |
| real server, constant guessing | 1,782 | 0.21 | 0.44 |

and this many trainings after the first attack it is stopped, by the share of attacks in what it learns:

| attacks | people | real server | constant guessing |
| --: | --: | --: | --: |
| 3% | not noticed | not noticed | 21 |
| 5% | 16 | 19 | 18 |
| 10% | 11 | 15 | 16 |
| 25% | 11 | 15 | 14 |

at 3% the known attacks still score 0.42 and 0.44 on average, so the model is duller but not blind.

the 0.40 was picked with these numbers in view, so it was checked afterwards on material that had no part in that: six other groups of made up people, and the two real logs started at another point and cut into other pieces. single results went down to 0.19, but the average of 20 was never under 0.65 (people, 264 trainings), 0.57 (real server, 391) and 0.46 (constant guessing, 1,638).

played through day by day with the code of the service, none of the three untouched logs (30, 32 and 29 days) ever stopped the model. with 5% attacks in it the real server's was stopped on day 23, after 252 of them, and the older copy scored the known attacks 0.79. it learns again a week later, so if the attacks go on it is stopped again.

**what the test does not see.** it knows 15 attacks, so it says most about these. fed with 13 other kinds, the ones in the engine's demo, the model forgot those first. with every fourth learned event being one of them:

| | the 13 fed, before and after | the 15 it is tested on | stopped after |
| :-- | :-- | :-- | :-- |
| people | 0.58, 0.20 | 0.68, 0.42 | not at all, in 36 trainings |
| real server | 0.63, 0.13 | 0.72, 0.32 | 18 trainings |
| constant guessing | 0.74, 0.25 | 0.77, 0.29 | 17 trainings |

in the service these 13 would not get that far: the engine finds them, and what it finds is never learned. the test is for what slips past that, and it is no proof that nothing did.

**once a week** `secondary/poison_detector.py` looks at three more things: whether the results fall from day to day, whether ordinary events score lower than the week before, and how the model compares with a copy from its first good day. they can only make the audit say "watch", they never stop the model. with 3% attacks in it they said so on 27 to 44% of the days, but on the untouched log of the real server also on 13%.

**what was left out, and why.** the audit used to count how much of what the model learned looks like an attack. that says nothing about tampering. on untouched logs it was 0.5% (the engine's demo), 7 to 8% (generated servers), 9 to 15% (people), and 100% on the real server from the first day to the last. with attacks fed to it, at the moment the model failed its test, the share had risen by no more than 6 points on the generated logs, which is what it does by itself, and had fallen by 3 to 10 points on the real server.

keeping the old model whenever a training fails the test was tried too. it catches a teacher sooner, but the model then stops following what is normal: on the untouched log with constant guessing it flagged 8.6% of the harmless events instead of 3.6%, and refused 45 of 168 trainings.

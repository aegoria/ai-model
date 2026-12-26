"""the drift model for windows logs, which works on files and has nothing to do with the live service."""

import json
import os
import pickle
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from conftest import ROOT
from test_storage import Planted

from baseline_profiler import BaselineProfiler
from batch_runner import BatchRunner
from features import build_all_features
from log_store import LogStore
from long_term_monitor import LongTermMonitor, find_slow_drift
from parse_logs import parse_log
from pipeline import DriftDetectionPipeline
from primary.model_health import CANARY_EVENTS

TODAY = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
MIMIKATZ = {"EventID": 4688, "Hostname": "dc1", "SubjectUserName": "bob", "CommandLine": "mimikatz.exe sekurlsa::logonpasswords",
            "NewProcessName": r"C:\Users\bob\x.exe", "ParentProcessName": r"C:\Program Files\Microsoft Office\WINWORD.EXE"}


def windows_events(day: datetime, count: int = 60) -> pd.DataFrame:
    """a day of three people and a backup job, the way a windows log says it."""
    rng = random.Random(day.toordinal())
    at, events = day, []
    for _ in range(count):
        at += timedelta(seconds=rng.randint(5, 90))
        event = {"TimeCreated": at.isoformat(), "EventID": 4624, "Hostname": rng.choice(["ws1", "ws2", "dc1"]),
                 "SubjectUserName": rng.choice(["alice", "bob", "carol", "svc_backup"])}
        if rng.random() > 0.5:
            event.update(EventID=4688, NewProcessName=r"C:\Windows\System32\svchost.exe",
                         ParentProcessName=r"C:\Windows\explorer.exe", CommandLine=rng.choice(["svchost.exe -k netsvcs", "NA"]))
        events.append(event)
    return pd.DataFrame(events)


def write(path, events: pd.DataFrame) -> str:
    # v == v leaves out the cells a table had to fill in
    path.write_text("\n".join(json.dumps({k: v for k, v in e.items() if v == v}) for e in events.to_dict("records")))
    return str(path)


@pytest.fixture
def week(tmp_path) -> str:
    return write(tmp_path / "week.json", pd.concat([windows_events(TODAY - timedelta(days=d)) for d in range(5, 0, -1)]))


@pytest.fixture
def today(tmp_path) -> str:
    events = windows_events(TODAY).to_dict("records")
    events.append({**MIMIKATZ, "TimeCreated": (TODAY + timedelta(hours=3)).isoformat()})
    return write(tmp_path / "today.json", pd.DataFrame(events))


@pytest.fixture
def runner(tmp_path) -> BatchRunner:
    return BatchRunner(str(tmp_path / "store"), str(tmp_path / "models"), str(tmp_path / "out"))


def test_most_known_attacks_are_among_the_strangest_events(runner, week, tmp_path):
    attacks = [{**e, "timestamp": (TODAY + timedelta(hours=3, minutes=n)).isoformat(), "attack": 1} for n, e in enumerate(CANARY_EVENTS)]
    ordinary = windows_events(TODAY, 200).rename(columns={"TimeCreated": "timestamp", "EventID": "event_id", "Hostname": "computer"})
    result = runner.run([week, write(tmp_path / "live.json", pd.concat([ordinary, pd.DataFrame(attacks)]))])
    strangest = result.sort_values("anomaly_score", ascending=False).head(len(attacks))
    assert strangest["attack"].sum() > len(attacks) / 2


def test_scores_belong_to_their_events_whatever_the_order(today):
    events = parse_log(today)
    sorted_log, mixed_log = DriftDetectionPipeline().run(events), DriftDetectionPipeline().run(events.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(sorted_log, mixed_log)


def test_saved_models_are_the_ones_that_were_trained(runner, week, today):
    trained = runner.run([week, today])
    reused = BatchRunner(str(runner.store.root), runner.models_dir, runner.output_dir).run(use_saved_models=True)
    assert reused["anomaly_score"].tolist() == trained["anomaly_score"].tolist()


def test_no_pickle_is_opened(runner, week, today, tmp_path):
    for folder, names in (("models", ["ueba", "process", "lateral", "temporal"]), ("profiles", ["baseline_profiles"])):
        (tmp_path / folder).mkdir()
        for name in names:
            (tmp_path / folder / f"{name}.pkl").write_bytes(pickle.dumps(Planted(str(tmp_path / "code_ran"))))
    runner.run([week])
    with pytest.raises(SystemExit, match="no saved models"):
        runner.run(score_only=today, use_saved_models=True)
    assert not BaselineProfiler(str(tmp_path / "profiles")).load()
    runner.run([today])
    assert not (tmp_path / "code_ran").exists()


def events_at(*minutes, **fields) -> pd.DataFrame:
    return pd.DataFrame([{"timestamp": (TODAY + timedelta(minutes=m)).isoformat(), "event_id": 4625, "SubjectUserName": "bob", **fields}
                         for m in minutes])


def test_the_last_hour_is_an_hour():
    # pandas 3 keeps times in microseconds. counted as nanoseconds, an hour lasted 41 days
    user = build_all_features(events_at(0, 30, 59, 61, 300))["user"]
    assert user["user_failed_logon_1h"].tolist() == [1, 2, 3, 3, 1]
    assert user["user_logon_rate_1h"].tolist() == [1, 2, 3, 3, 1]


def test_an_event_without_a_readable_time_is_left_out():
    events = pd.concat([events_at(0, 5), events_at(0).assign(timestamp="yesterday")])
    assert [len(table) for table in build_all_features(events).values()] == [2] * 4


def test_logs_that_call_the_account_user():
    events = events_at(0, 1, 2, 3).drop(columns="SubjectUserName").assign(user=["ann", "bob"] * 2)
    assert build_all_features(events)["user"]["user_failed_logon_1h"].tolist() == [1, 1, 2, 2]


def test_a_day_can_come_in_several_files(tmp_path):
    store = LogStore(str(tmp_path / "store"))
    events = windows_events(TODAY)
    store.ingest(write(tmp_path / "morning.json", events[:40]))
    store.ingest(write(tmp_path / "all.json", events))
    store.ingest(str(tmp_path / "all.json"))
    stored = store.get_today()
    assert len(stored) == len(events)
    assert (stored["CommandLine"] == "NA").sum() == (events["CommandLine"] == "NA").sum()


def test_two_programs_started_in_the_same_second_are_two_events(tmp_path):
    store = LogStore(str(tmp_path / "store"))
    both = pd.DataFrame([{**MIMIKATZ, "TimeCreated": TODAY.isoformat(), "CommandLine": c} for c in ("whoami", "mimikatz")])
    for _ in range(2):
        store.ingest(write(tmp_path / "both.json", both))
    assert sorted(store.get_today()["CommandLine"]) == ["mimikatz", "whoami"]


def test_someone_who_changes_is_found(tmp_path):
    store = LogStore(str(tmp_path / "store"))
    for d in range(12, 0, -1):
        events = windows_events(TODAY - timedelta(days=d), 120)
        if d <= 5:  # bob starts to work on another machine, with another program
            bob = events["SubjectUserName"] == "bob"
            events.loc[bob, "Hostname"], events.loc[bob, "EventID"] = "dc9", 4688
            events.loc[bob, "NewProcessName"] = r"C:\Temp\new.exe"
            events.loc[bob, "CommandLine"] = [f"new.exe --step {i} -enc SQBFAFgA" for i in range(bob.sum())]
        store.ingest(write(tmp_path / "day.json", events))
    days = store.available_dates()
    BaselineProfiler(str(tmp_path / "profiles")).fit(store.get_date_range(days[0], days[5])).save()

    monitor = LongTermMonitor(str(store.root), str(tmp_path / "profiles"), str(tmp_path / "ledger.csv"), str(tmp_path / "alerts.json"), 0)
    alerts = [monitor.evaluate(day) for day in days][-1]
    assert {a["entity"] for a in alerts if a["level"] == "ALERT"} == {"bob"}
    rows = len(monitor.ledger())
    monitor.evaluate(days[-1])
    assert len(monitor.ledger()) == rows    # the same day again is not another run


def test_a_calm_history_makes_no_alert():
    ledger = pd.DataFrame([{"entity_name": "alice", "window_end": f"2026-12-{d:02}", "drift_score": 0.1 + d / 1000,
                            "drift_level": "STABLE"} for d in range(1, 15)])
    assert find_slow_drift(ledger) == []


def test_the_commands_work_on_a_console_without_unicode(tmp_path, week, today):
    # what a windows console and a mail from cron have in common
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    for command in (
        ["batch_runner.py", "--ingest", week, today], ["batch_runner.py", "--score-only", today, "--use-saved-models"],
        ["batch_runner.py", "--store-stats"], ["baseline_profiler.py"], ["long_term_monitor.py", "--reprocess-all"],
        ["long_term_monitor.py", "--show-entity", "bob"], ["long_term_monitor.py", "--leaderboard"],
        ["pipeline.py", today, "--strategy", "geometric_mean"], ["parse_logs.py", today],
    ):
        done = subprocess.run([sys.executable, str(ROOT / "drift_detector" / command[0]), *command[1:]],
                              cwd=tmp_path, env=env, capture_output=True, timeout=120)
        assert done.returncode == 0 and done.stdout and not done.stderr, (command, done.stderr.decode(errors="replace")[-600:])

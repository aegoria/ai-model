import pandas as pd
from conftest import normal_events

from primary.rule_engine import RuleEngine


def login_failure(second: int, source: str = "192.0.2.1") -> dict:
    return {"event_id": 4625, "timestamp": f"2026-11-02T10:00:{second:02}Z", "SubjectUserName": "root",
            "computer": "web", "IpAddress": source}


MIMIKATZ = {"event_id": 4688, "timestamp": "2026-11-02T10:00:00Z", "SubjectUserName": "bob", "computer": "ws1",
            "NewProcessName": "mimikatz.exe", "CommandLine": "mimikatz.exe sekurlsa::logonpasswords"}


def test_one_failed_login_is_not_a_burst(engine):
    assert engine.process_event(login_failure(0)) is None


def test_five_failed_logins_are(engine):
    alerts = [engine.process_event(login_failure(s)) for s in range(5)]
    assert alerts[:4] == [None] * 4
    assert alerts[4] is not None


def test_failures_from_different_sources_do_not_add_up(engine):
    assert not any(engine.process_event(login_failure(s, f"192.0.2.{s}")) for s in range(9))


def test_alert_is_as_severe_as_its_rule(engine):
    assert engine.process_event(MIMIKATZ).severity == "CRITICAL"


def test_repeats_merge_by_event_time(engine):
    assert engine.process_event(MIMIKATZ)
    assert engine.process_event({**MIMIKATZ, "timestamp": "2026-11-02T10:05:00Z"}) is None
    assert engine.process_event({**MIMIKATZ, "timestamp": "2026-11-02T14:00:00Z"})


def test_maintenance_mode_is_silent(engine):
    engine.enable_maintenance_mode(5)
    assert engine.process_event(MIMIKATZ) is None


def test_attacks_are_not_learned(engine):
    engine.process_event(MIMIKATZ)
    assert len(engine.scorer._buffer) == 0


def test_rule_engines_do_not_share_rules():
    first, second = RuleEngine(), RuleEngine()
    first.rules.clear()
    assert second.rules


def test_daily_and_weekly_run(engine):
    daily = engine.run_daily(pd.DataFrame(normal_events(300)))
    assert len(daily["scored_df"]) == 300
    assert daily["health_check"]["status"] == "HEALTHY"
    assert engine.run_weekly()["verdict"] == "CLEAN"  # first run, saves the reference
    assert engine.run_weekly()["verdict"] == "CLEAN"


def test_audit_catches_a_desensitised_model(engine):
    from primary.model_health import CANARY_EVENTS
    engine.scorer.score_many(normal_events(400))
    engine.run_weekly()
    # someone found a way around the learning filter and fed it attacks for days
    engine.scorer.score_many([{**e, "timestamp": f"2026-11-{3 + i % 20:02}T10:00:00Z"}
                              for i in range(140) for e in CANARY_EVENTS])
    assert engine.run_weekly()["verdict"] in ("SUSPICIOUS", "POISONED")
    assert engine.health.is_frozen


def test_rollback_with_a_single_snapshot(engine):
    engine.scorer.score_many(normal_events(200))
    engine.health.take_snapshot("weekly")
    seen = len(engine.scorer._buffer)
    engine.scorer.score_many(normal_events(100, seed=4))
    engine.health.freeze("test")
    assert engine.health.rollback(-2)
    assert len(engine.scorer._buffer) == seen
    assert engine.health.is_frozen

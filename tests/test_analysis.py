import copy
import os
import subprocess
import sys

import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from analysis import Analyst
from api_server import create_app
from rust_adapter import convert_event


@pytest.fixture
def analyst(engine) -> Analyst:
    return Analyst(engine)


def test_demo_report(analyst, demo_report):
    result = analyst.analyze(demo_report)
    from_engine = [a for a in result["alerts"] if a["source"] == "ENGINE"]
    assert len(from_engine) == len(demo_report["findings"])
    assert result["ai_threat_score"] > 0.9
    assert result["alerts"][0]["severity"] == "CRITICAL"
    assert {i["incident_id"] for i in result["incidents"]} == {i["id"] for i in demo_report["incidents"]}
    assert any(i["model_agrees"] and i["reasons"] for i in result["incidents"])


def test_same_report_twice_changes_nothing(analyst, demo_report):
    first = analyst.analyze(demo_report)
    learned = len(analyst.engine.scorer._buffer)
    second = analyst.analyze(demo_report)
    assert [(a["alert_id"], a["final_score"]) for a in first["alerts"]] == \
        [(a["alert_id"], a["final_score"]) for a in second["alerts"]]
    assert len(analyst.engine.scorer._buffer) == learned


def test_evidence_of_findings_is_not_learned(analyst, demo_report):
    analyst.analyze(demo_report)
    evidence = {i for f in demo_report["findings"] if f["severity"] in ("medium", "high", "critical") for i in f["event_ids"]}
    total = len(demo_report["attack_timeline"]["events"])
    assert len(analyst.engine.scorer._buffer) <= total - len(evidence)


def test_logs_from_elsewhere_are_not_learned(analyst, demo_report):
    before = len(analyst.engine.scorer._buffer)
    result = analyst.analyze(demo_report, learn=False)
    assert result["alerts"] and len(analyst.engine.scorer._buffer) == before


def test_growing_report_keeps_alert_ids(analyst, demo_report):
    smaller = copy.deepcopy(demo_report)
    smaller["attack_timeline"]["events"] = smaller["attack_timeline"]["events"][:-20]
    before = {a["alert_id"] for a in analyst.analyze(smaller)["alerts"] if a["source"] == "ENGINE"}
    assert before <= {a["alert_id"] for a in analyst.analyze(demo_report)["alerts"]}


def test_an_attack_keeps_its_score_after_the_engine_dropped_its_events(analyst, demo_report):
    later = copy.deepcopy(demo_report)
    later["attack_timeline"]["events"] = later["attack_timeline"]["events"][-20:]
    first, second = analyst.analyze(demo_report), analyst.analyze(later)
    alerts = [{a["alert_id"]: (a["final_score"], a["event_count"], a["reasons"]) for a in r["alerts"] if a["source"] == "ENGINE"}
              for r in (first, second)]
    assert alerts[0] == alerts[1]
    assert first["incidents"] == second["incidents"]


@pytest.mark.parametrize("report", [
    {}, {"attack_timeline": None}, {"attack_timeline": {"events": [None, 3, {}]}}, {"findings": ["x"], "incidents": None},
    {"findings": [{"severity": "odd", "event_ids": ["missing"]}]},
])
def test_odd_reports(analyst, report):
    assert 0 <= analyst.analyze(report)["ai_threat_score"] <= 1


def test_old_reports_without_findings_still_work(analyst, demo_report):
    old = {"attack_timeline": {"events": [
        {k: e.get(k) for k in ("timestamp", "event_type", "description", "severity", "source_ip", "username", "hostname")}
        for e in demo_report["attack_timeline"]["events"]
    ]}}
    result = analyst.analyze(old)
    assert any(a["title"].lower().startswith("brute force") for a in result["alerts"])


def test_a_flood_of_rule_alerts_is_cut_to_the_strongest(analyst):
    def event(number, command):
        return {"id": f"e{number}", "event_type": "ProcessExecution", "timestamp": "2026-11-02T10:00:00Z", "hostname": "ws1",
                "username": f"user{number}", "process_name": "cmd.exe", "command": command}

    events = [event(i, "net user /domain") for i in range(1100)] + [event(2000, "mimikatz sekurlsa::logonpasswords")]
    alerts = [a for a in analyst.analyze({"attack_timeline": {"events": events}})["alerts"] if a["source"] == "RULE"]
    assert len(alerts) == 1000 and alerts[0]["entity_name"] == "user2000"


def test_reasons_come_in_the_same_order_every_time(tmp_path):
    # the order of a set depends on a number python picks at every start
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); from analysis import Analyst; from unified_engine import UnifiedEngine; "
        "report = json.load(open(sys.argv[2], encoding='utf-8')); found = Analyst(UnifiedEngine(sys.argv[3])).analyze(report); "
        "print(json.dumps([i['reasons'] for i in found['incidents']]))"
    )
    runs = [
        subprocess.Popen([sys.executable, "-c", code, ROOT / "drift_detector", ROOT / "tests" / "fixtures" / "demo_report.json", tmp_path / seed],
                         stdout=subprocess.PIPE, env={**os.environ, "PYTHONHASHSEED": seed})
        for seed in ("1", "2", "3")
    ]
    assert len({run.communicate(timeout=120)[0] for run in runs}) == 1
    assert all(run.returncode == 0 for run in runs)


def test_adapter_trusts_the_outcome_over_the_wording():
    event = {"event_type": "Authentication", "outcome": "success", "description": "login after failed attempts"}
    assert convert_event(event)["event_id"] == 4624
    assert convert_event({"event_type": "Authentication", "description": "failed login"})["event_id"] == 4625


def test_api(tmp_path, demo_report):
    here = {"base_url": "http://localhost", "client": ("127.0.0.1", 40000)}
    with TestClient(create_app(str(tmp_path), token=""), **here) as client:
        assert client.get("/health").json()["model"] == "learning"
        assert client.post("/analyze", json=demo_report).json()["events_analyzed"] > 200
        assert client.get("/health").json()["model"] == "ready"
        status = client.get("/model/status").json()
        assert status["ready"] and status["latest_status"] == "HEALTHY"
        assert client.post("/model/audit").json()["verdict"] == "CLEAN"
        too_many = {"attack_timeline": {"events": [{}] * 20_001}}
        assert client.post("/analyze", json=too_many).status_code == 413
        assert client.post("/analyze", json=[1]).status_code == 422
    # saved on shutdown, so a restart continues where it left off
    with TestClient(create_app(str(tmp_path), token=""), **here) as client:
        assert client.get("/health").json()["model"] == "ready"

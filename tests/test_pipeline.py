import httpx
import pandas as pd
import pytest
from conftest import normal_events

import pipeline_orchestrator as orchestrator
from analysis import Analyst
from pipeline import DriftDetectionPipeline
from report_pdf import generate_report_pdf


class FakeServices:
    """the three services behind one transport. answers the live stream with two versions."""

    def __init__(self, report: dict, analyst: Analyst):
        self.report, self.analyst = report, analyst
        self.stored: list[dict] = []
        self.polled: list[str] = []
        self.dashboard_failures = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        import json
        path = request.url.path
        # each service gets its own secret and never the other one
        wanted, unwanted = ("x-aegoria-token", "authorization") if path == "/reports" else ("authorization", "x-aegoria-token")
        assert wanted in request.headers and unwanted not in request.headers, path
        if path == "/analyze":
            return httpx.Response(200, json=self.analyst.analyze(json.loads(request.content)))
        if path == "/reports":
            assert request.headers["x-aegoria-token"] == "secret"
            if self.dashboard_failures:
                self.dashboard_failures -= 1
                return httpx.Response(503)
            self.stored.append(json.loads(request.content))
            return httpx.Response(201, json={"id": 1})
        if path == "/report":
            after = request.url.params.get("after")
            if after is None:
                return httpx.Response(200, json=self.report)
            self.polled.append(after)
            revision = len(self.stored) + 1
            live = {**self.report, "mode": "stream", "revision": revision}
            return httpx.Response(200, json=live, headers={"x-report-version": f"{self.report['report_id']}.{revision}"})
        return httpx.Response(200, json={})


@pytest.fixture
def services(monkeypatch, engine, demo_report):
    fake = FakeServices(demo_report, Analyst(engine))
    client = httpx.Client
    monkeypatch.setattr(orchestrator.httpx, "Client", lambda: client(transport=httpx.MockTransport(fake)))
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _: None)
    monkeypatch.setenv("AEGORIA_INGEST_TOKEN", "secret")
    monkeypatch.setenv("AEGORIA_SERVICE_TOKEN", "another secret")
    return fake


def test_single_run(services, tmp_path):
    result = orchestrator.run_pipeline("http://rust", "http://ai", "http://dash", str(tmp_path / "r.pdf"))
    assert result["dashboard_result"] == {"id": 1}
    stored = services.stored[0]
    assert stored["status"] == "complete"
    assert stored["incidents"] and stored["findings"] and stored["ai_analysis"]["alerts"]
    assert (tmp_path / "r.pdf").read_bytes().startswith(b"%PDF")


def test_watch_updates_one_report(services):
    orchestrator.watch("http://rust", "http://ai", "http://dash", rounds=2)
    assert len({r["report_name"] for r in services.stored}) == 1
    assert [r["revision"] for r in services.stored] == [1, 2]
    assert services.stored[0]["status"] == "live"
    assert services.polled[1].endswith(".1")


def test_watch_sends_again_what_the_dashboard_missed(services):
    services.dashboard_failures = 1
    orchestrator.watch("http://rust", "http://ai", "http://dash", rounds=1)
    assert services.polled == ["none", "none"]


def test_imports_carry_their_source():
    combined = orchestrator.merge({"report_id": "x", "incidents": []}, {}, "secrepo")
    assert combined["report_name"] == "import secrepo" and combined["source"] == "secrepo"
    assert orchestrator.merge({"incidents": []}, {})["source"] is None


def test_without_a_service_token_nothing_is_sent(monkeypatch):
    monkeypatch.setenv("AEGORIA_SERVICE_TOKEN", " ")
    assert orchestrator.service_auth() == {}


@pytest.mark.parametrize("body, said", [
    ({"error": "send a token"}, "send a token"),
    ({"detail": "at most 20000 events"}, "at most 20000 events"),
    (["surprise"], "status 401"),
])
def test_a_refusal_is_passed_on_in_the_services_own_words(body, said):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401, json=body))) as client:
        with pytest.raises(orchestrator.PipelineError, match=f"engine answered: {said}"):
            orchestrator.scan(client, "http://rust")
        with pytest.raises(orchestrator.PipelineError, match=f"ai service answered: {said}"):
            orchestrator.analyze(client, "http://ai", {})


def test_engine_down_is_a_clear_error(tmp_path):
    with pytest.raises(orchestrator.PipelineError, match="not reachable"):
        orchestrator.run_pipeline("http://127.0.0.1:9", pdf_output=None)


def test_pdf_survives_hostile_text(tmp_path):
    nasty = "<b>bold</b> & <font color='red'> </para> 攻击 " + "x" * 5000
    report = {
        "risk_score": 10, "report_name": nasty, "timestamp": "not a date",
        "incidents": [{"id": 1, "title": nasty, "finding_ids": [1], "recommendations": [nasty]}],
        "findings": [{"id": 1, "title": nasty, "description": nasty}],
        "attack_timeline": {"events": [{"severity": "high", "description": nasty, "hostname": nasty}] * 100},
    }
    assert generate_report_pdf(report, str(tmp_path / "x.pdf"))
    assert generate_report_pdf({}, str(tmp_path / "empty.pdf"))


def test_offline_drift_model_still_runs():
    result = DriftDetectionPipeline().run(pd.DataFrame(normal_events(120)))
    assert len(result) == 120

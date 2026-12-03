"""
pipeline_orchestrator.py
------------------------
runs the full aegoria pipeline across the three services:

  0. preflight          check /health on every service
  1. rust scan          post {rust}/scan
  2. rust report        get  {rust}/report   (falls back to `aegoria-rust demo`)
  3. ai analysis        post {ai}/analyze
  4. merge              rust report + ai analysis
  5. store              post {dashboard}/reports   (x-aegoria-token header)
  6. pdf                reports/aegoria_final_report.pdf

every url can be set by flag, environment variable or an ai-model/.env file:
  aegoria_rust_url, aegoria_ai_url, aegoria_dashboard_url, aegoria_ingest_token

usage:
    python pipeline_orchestrator.py
    python pipeline_orchestrator.py --demo
    python pipeline_orchestrator.py --report-file saved_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, os.path.dirname(__file__))

from report_pdf import generate_report_pdf

REPO_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """read simple key=value lines into os.environ. real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        if key and value:
            os.environ.setdefault(key, value)


load_env_file(REPO_DIR / ".env")

RUST_URL = os.environ.get("AEGORIA_RUST_URL", "http://localhost:3000")
AI_URL = os.environ.get("AEGORIA_AI_URL", "http://localhost:5001")
DASHBOARD_URL = os.environ.get("AEGORIA_DASHBOARD_URL", "http://localhost:3001")
INGEST_TOKEN = os.environ.get("AEGORIA_INGEST_TOKEN", "")
PDF_OUTPUT = str(REPO_DIR / "reports" / "aegoria_final_report.pdf")

# the orchestrator expects the repos to be checked out side by side
RUST_DIR = REPO_DIR.parent / "aegoria-rust"
RECON_KEYWORDS = ("nmap", "masscan", "hydra", "john", "hashcat", "nc", "ssh", "sudo", "powershell")


class PipelineError(RuntimeError):
    """raised when a required stage cannot continue."""


def banner(msg: str) -> None:
    print(f"\n{'=' * 60}\n  {msg}\n{'=' * 60}")


def empty_report() -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system_health": "healthy",
        "events_processed": 0,
        "risk_score": 0,
        "risk_level": "low",
        "pipeline_metrics": {},
        "event_distribution": {},
        "threat_tags_summary": [],
        "detected_threats": {},
        "correlation_findings": [],
        "recommendations": [],
        "attack_timeline": {"events": []},
    }


def preflight(client: httpx.Client, urls: dict[str, str]) -> dict[str, bool]:
    banner("preflight: service health")
    status = {}
    for name, url in urls.items():
        try:
            ok = client.get(f"{url}/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            ok = False
        status[name] = ok
        print(f"  {name:<10} {url:<28} {'up' if ok else 'down'}")
    return status


def find_rust_binary() -> Path | None:
    suffix = ".exe" if os.name == "nt" else ""
    for profile in ("release", "debug"):
        candidate = RUST_DIR / "target" / profile / f"aegoria-rust{suffix}"
        if candidate.exists():
            return candidate
    return None


def run_rust_demo() -> dict | None:
    """run `aegoria-rust demo` and parse the report it prints on stdout."""
    binary = find_rust_binary()
    if binary is None:
        print(f"  rust binary not found under {RUST_DIR / 'target'} (run `cargo build` first)")
        return None

    print(f"  running {binary.name} demo")
    try:
        result = subprocess.run(
            [str(binary), "demo"], capture_output=True, text=True, timeout=60, cwd=RUST_DIR
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"  demo failed: {exc}")
        return None

    stdout = result.stdout.strip()
    start = stdout.find("{")
    if result.returncode != 0 or start == -1:
        print(f"  demo produced no report. stderr: {result.stderr.strip()[:300]}")
        return None
    try:
        # raw_decode stops at the end of the object, so any trailing output is ignored
        report, _ = json.JSONDecoder().raw_decode(stdout[start:])
    except json.JSONDecodeError as exc:
        print(f"  could not parse demo json: {exc}")
        return None
    print(f"  demo report: {report.get('events_processed', 0)} events, risk {report.get('risk_score', 0)}")
    return report


def step_scan(client: httpx.Client, rust_url: str) -> None:
    banner("step 1: rust telemetry scan")
    try:
        resp = client.post(f"{rust_url}/scan", timeout=60.0)
        resp.raise_for_status()
        result = resp.json()
        print(f"  events analyzed: {result.get('events_analyzed', 0)}")
        print(f"  risk: {result.get('risk_score', 'n/a')} ({result.get('risk_level', 'n/a')})")
    except httpx.HTTPError as exc:
        print(f"  scan unavailable ({exc.__class__.__name__}), demo data will be used")


def step_get_report(client: httpx.Client, rust_url: str) -> dict:
    banner("step 2: retrieve security report")
    try:
        resp = client.get(f"{rust_url}/report", timeout=30.0)
        resp.raise_for_status()
        report = resp.json()
        if report.get("events_processed", 0) > 0:
            print(f"  live report: {report['events_processed']} events")
            return report
        print("  live report is empty, falling back to demo data")
    except httpx.HTTPError:
        print("  rust api unavailable, falling back to demo data")

    report = run_rust_demo()
    if report:
        return report
    print("  no demo data available, continuing with an empty report")
    return empty_report()


def load_report_file(path: str) -> dict:
    banner(f"step 2: load report from {path}")
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read report file: {exc}") from exc
    if not isinstance(report, dict):
        raise PipelineError("report file must contain a json object")
    print(f"  {report.get('events_processed', 0)} events, risk {report.get('risk_score', 0)}")
    return report


def step_ai_analyze(client: httpx.Client, ai_url: str, report: dict) -> dict:
    banner("step 3: ai threat analysis")
    try:
        resp = client.post(f"{ai_url}/analyze", json=report, timeout=120.0)
        resp.raise_for_status()
    except httpx.ConnectError as exc:
        raise PipelineError(
            f"ai service not reachable at {ai_url}. start it with: "
            "python -m uvicorn drift_detector.api_server:app --port 5001"
        ) from exc
    except httpx.HTTPError as exc:
        raise PipelineError(f"ai analysis failed: {exc}") from exc

    analysis = resp.json()
    print(f"  threat score:   {analysis.get('ai_threat_score', 'n/a')}")
    print(f"  classification: {analysis.get('ai_threat_classification', 'n/a')}")
    print(f"  confidence:     {analysis.get('confidence_score', 'n/a')}")
    print(f"  mitre:          {analysis.get('primary_mitre_technique', 'n/a')}")
    print(f"  alerts:         {len(analysis.get('alerts', []))}")
    return analysis


def step_merge(rust_report: dict, ai_analysis: dict) -> dict:
    banner("step 4: merge rust + ai results")
    events = (rust_report.get("attack_timeline") or {}).get("events", [])

    source_ips = Counter(ev["source_ip"] for ev in events if ev.get("source_ip"))
    severities = Counter(str(ev.get("severity", "unknown")).lower() for ev in events)
    processes: Counter[str] = Counter()
    for ev in events:
        words = set(str(ev.get("description", "")).lower().replace(".", " ").split())
        processes.update(k for k in RECON_KEYWORDS if k in words)

    now = datetime.now(timezone.utc)
    combined = {
        "report_name": f"aegoria_report_{now:%Y%m%d_%H%M%S}",
        "generated_at": now.isoformat(),
        "status": "complete",
        "summary": (
            f"risk {rust_report.get('risk_level', 'unknown')} ({rust_report.get('risk_score', 0)}), "
            f"ai {ai_analysis.get('ai_threat_classification', 'unknown')} "
            f"({ai_analysis.get('ai_threat_score', 0)})"
        ),
        "risk_score": rust_report.get("risk_score", 0),
        "risk_level": rust_report.get("risk_level", "unknown"),
        "system_health": rust_report.get("system_health", "unknown"),
        "events_processed": rust_report.get("events_processed", 0),
        "detected_threats": rust_report.get("detected_threats", {}),
        "correlation_findings": rust_report.get("correlation_findings", []),
        "attack_timeline": rust_report.get("attack_timeline", {"events": []}),
        "recommendations": rust_report.get("recommendations", []),
        "threat_tags_summary": rust_report.get("threat_tags_summary", []),
        "ai_analysis": ai_analysis,
        "event_distribution": rust_report.get("event_distribution", {}),
        "pipeline_metrics": rust_report.get("pipeline_metrics", {}),
        "timeline_summary": dict(severities),
        "top_source_ips": dict(source_ips.most_common(10)),
        "top_attack_vectors": ai_analysis.get("top_attack_vectors", []),
        "most_common_processes": dict(processes.most_common(10)),
    }
    print(f"  {combined['report_name']}: {len(events)} timeline events")
    return combined


def step_store_dashboard(client: httpx.Client, dashboard_url: str, combined: dict) -> dict | None:
    banner("step 5: store report in dashboard")
    if not INGEST_TOKEN:
        print("  aegoria_ingest_token is not set, the dashboard will reject the upload")
    try:
        resp = client.post(
            f"{dashboard_url}/reports",
            json=combined,
            headers={"x-aegoria-token": INGEST_TOKEN},
            timeout=30.0,
        )
        resp.raise_for_status()
    except httpx.ConnectError:
        print(f"  dashboard not reachable at {dashboard_url}, the pdf is still generated")
        return None
    except httpx.HTTPStatusError as exc:
        print(f"  dashboard refused the report ({exc.response.status_code}): {exc.response.text[:200]}")
        return None
    except httpx.HTTPError as exc:
        print(f"  could not store report: {exc}")
        return None

    stored = resp.json()
    print(f"  stored report #{stored.get('id', '?')} "
          f"({stored.get('logs_ingested', 0)} logs, {stored.get('alerts_ingested', 0)} alerts)")
    return stored


def step_generate_pdf(rust_report: dict, ai_analysis: dict, output_path: str) -> str:
    banner("step 6: pdf report")
    return generate_report_pdf({"rust_report": rust_report, "ai_analysis": ai_analysis}, output_path)


def run_pipeline(
    rust_url: str = RUST_URL,
    ai_url: str = AI_URL,
    dashboard_url: str = DASHBOARD_URL,
    pdf_output: str = PDF_OUTPUT,
    skip_scan: bool = False,
    demo_mode: bool = False,
    report_file: str | None = None,
) -> dict:
    """execute the full pipeline and return every intermediate result."""
    banner("aegoria pipeline")
    with httpx.Client() as client:
        services = preflight(client, {"rust": rust_url, "ai": ai_url, "dashboard": dashboard_url})
        if not services["ai"]:
            raise PipelineError(f"ai service is down at {ai_url}, nothing to analyze with")

        if report_file:
            rust_report = load_report_file(report_file)
        elif demo_mode:
            banner("step 2: rust demo dataset")
            rust_report = run_rust_demo()
            if rust_report is None:
                raise PipelineError("demo mode needs a built rust binary (cargo build in aegoria-rust)")
        else:
            if not skip_scan and services["rust"]:
                step_scan(client, rust_url)
            rust_report = step_get_report(client, rust_url)

        ai_analysis = step_ai_analyze(client, ai_url, rust_report)
        combined = step_merge(rust_report, ai_analysis)
        stored = step_store_dashboard(client, dashboard_url, combined)

    pdf_path = step_generate_pdf(rust_report, ai_analysis, pdf_output)

    banner("pipeline complete")
    print(f"  risk:      {rust_report.get('risk_score', 0)} ({rust_report.get('risk_level', 'n/a')})")
    print(f"  events:    {rust_report.get('events_processed', 0)}")
    print(f"  ai:        {ai_analysis.get('ai_threat_classification', 'n/a')} "
          f"({ai_analysis.get('ai_threat_score', 'n/a')})")
    print(f"  dashboard: {'report #' + str(stored.get('id')) if stored else 'not stored'}")
    print(f"  pdf:       {pdf_path}\n")

    return {
        "rust_report": rust_report,
        "ai_analysis": ai_analysis,
        "combined": combined,
        "dashboard_result": stored,
        "pdf_path": pdf_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="aegoria pipeline orchestrator")
    parser.add_argument("--rust-url", default=RUST_URL)
    parser.add_argument("--ai-url", default=AI_URL)
    parser.add_argument("--dashboard-url", default=DASHBOARD_URL)
    parser.add_argument("--pdf-output", default=PDF_OUTPUT)
    parser.add_argument("--skip-scan", action="store_true", help="read the last report without scanning")
    parser.add_argument("--demo", action="store_true", help="use the rust demo dataset")
    parser.add_argument("--report-file", help="analyze a saved rust report instead of calling the engine")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        run_pipeline(
            rust_url=args.rust_url,
            ai_url=args.ai_url,
            dashboard_url=args.dashboard_url,
            pdf_output=args.pdf_output,
            skip_scan=args.skip_scan,
            demo_mode=args.demo,
            report_file=args.report_file,
        )
    except PipelineError as exc:
        print(f"\n  pipeline stopped: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

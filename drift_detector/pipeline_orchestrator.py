"""
pipeline_orchestrator.py
------------------------
connects the three services.

one run:    rust scan > ai analysis > dashboard > pdf
log files:  the same for files from elsewhere, which the model does not learn from
watching:   the same without the pdf, again every time the rust engine sees something new

urls and tokens come from flags, the environment or ai-model/.env:
  AEGORIA_RUST_URL, AEGORIA_AI_URL, AEGORIA_DASHBOARD_URL
  AEGORIA_SERVICE_TOKEN  what the engine and the ai service ask for, when they were started with one
  AEGORIA_INGEST_TOKEN   what the dashboard asks for
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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
PDF_OUTPUT = str(REPO_DIR / "reports" / "aegoria_report.pdf")

# demo mode runs the engine's binary, expected next to this repo unless AEGORIA_RUST_BIN says otherwise
RUST_DIR = REPO_DIR.parent / "aegoria-rust"
LONG_POLL_SECONDS = 25


class PipelineError(RuntimeError):
    """raised when a required stage cannot continue."""


def step(name: str, detail: str = "") -> None:
    print(f"  {name:<12} {detail}", flush=True)


def service_auth() -> dict[str, str]:
    """for the engine and the ai service only. the dashboard has a token of its own."""
    token = os.environ.get("AEGORIA_SERVICE_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def reason(response: httpx.Response) -> str:
    """what the service itself says went wrong."""
    try:
        body = response.json()
        return str(body.get("error") or body["detail"])[:300]
    except (ValueError, KeyError, AttributeError):
        return f"status {response.status_code}"


# ---------------------------------------------------------------------------
# rust engine
# ---------------------------------------------------------------------------

def find_rust_binary() -> Path:
    configured = os.environ.get("AEGORIA_RUST_BIN")
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [Path(configured)] if configured else [
        RUST_DIR / "target" / profile / f"aegoria-rust{suffix}" for profile in ("release", "debug")
    ]
    found = [c for c in candidates if c.is_file()]
    if not found:
        raise PipelineError(f"no engine binary at {candidates[0]}, run `cargo build --release` in aegoria-rust")
    return max(found, key=lambda p: p.stat().st_mtime)  # the newest build, not a forgotten one


def run_demo() -> dict:
    """the engine's bundled sample logs, analyzed by its command line."""
    binary = find_rust_binary()
    cwd = RUST_DIR if RUST_DIR.is_dir() else None
    try:
        result = subprocess.run([str(binary), "demo"], capture_output=True, text=True, timeout=60, cwd=cwd)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise PipelineError(f"could not run the engine demo: {exc}") from exc
    if result.returncode != 0:
        raise PipelineError(f"engine demo failed: {result.stderr.strip()[:300]}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"engine demo printed something that is not a report: {exc}") from exc


def run_files(paths: list[str], year: int | None = None) -> dict:
    """log files from somewhere else, analyzed by the engine's command line."""
    binary = find_rust_binary()
    command = [str(binary), "scan", *paths] + (["--year", str(year)] if year else [])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600,
                                env={**os.environ, "AEGORIA_MAX_SCAN_LINES": "0"})
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise PipelineError(f"could not run the engine: {exc}") from exc
    if result.returncode != 0:
        raise PipelineError(f"the engine could not read the logs: {result.stderr.strip()[:300]}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"the engine printed something that is not a report: {exc}") from exc


def _engine_error(exc: httpx.HTTPError, rust_url: str) -> PipelineError:
    if isinstance(exc, httpx.HTTPStatusError):
        return PipelineError(f"the rust engine answered: {reason(exc.response)}")
    return PipelineError(f"rust engine not reachable at {rust_url} ({exc.__class__.__name__})")


def scan(client: httpx.Client, rust_url: str, skip_scan: bool = False) -> dict:
    """a real report or an error. made up data must never end up in the dashboard by accident."""
    try:
        if not skip_scan:
            client.post(f"{rust_url}/scan", headers=service_auth(), timeout=120.0).raise_for_status()
        response = client.get(f"{rust_url}/report", headers=service_auth(), timeout=30.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        raise _engine_error(exc, rust_url) from exc


def load_report_file(path: str) -> dict:
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read report file: {exc}") from exc
    if not isinstance(report, dict):
        raise PipelineError("report file must contain a json object")
    return report


# ---------------------------------------------------------------------------
# ai service and dashboard
# ---------------------------------------------------------------------------

def analyze(client: httpx.Client, ai_url: str, report: dict, learn: bool = True) -> dict:
    try:
        params = None if learn else {"learn": "false"}
        response = client.post(f"{ai_url}/analyze", json=report, params=params, headers=service_auth(), timeout=300.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise PipelineError(f"the ai service answered: {reason(exc.response)}") from exc
    except httpx.HTTPError as exc:
        raise PipelineError(
            f"ai service not reachable at {ai_url}. start it with: "
            "python -m uvicorn drift_detector.api_server:app --port 5001"
        ) from exc


def merge(rust_report: dict, ai: dict, source: str | None = None) -> dict:
    """the rust report with the ai's view added, in the shape the dashboard stores."""
    events = (rust_report.get("attack_timeline") or {}).get("events") or []
    live = rust_report.get("mode") == "stream"
    at = rust_report.get("timestamp") or datetime.now(timezone.utc).isoformat()
    compact = "".join(c for c in at[:19] if c.isdigit())
    incidents = rust_report.get("incidents") or []
    headline = incidents[0]["title"] if incidents else "nothing suspicious found"
    if len(incidents) > 1:
        headline += f", and {len(incidents) - 1} more"
    if source:
        name = f"import {source}"
    elif live:
        name = f"live session {str(rust_report.get('report_id'))[:8]}"
    else:
        name = f"aegoria_report_{compact}"
    return {
        **rust_report,
        # a live session is one report that keeps changing, so its name must not
        "report_name": name,
        # where logs from elsewhere came from, so they can be told apart and removed again
        "source": source,
        "generated_at": at,
        "status": "live" if live else "complete",
        "summary": headline,
        "ai_analysis": ai,
        "severity_counts": Counter(str(e.get("severity", "unknown")).lower() for e in events),
        "top_source_ips": dict(Counter(e["source_ip"] for e in events if e.get("source_ip")).most_common(10)),
    }


def store(client: httpx.Client, dashboard_url: str, combined: dict) -> dict | None:
    """none when the dashboard is down or refuses. the analysis is still worth having without it."""
    token = os.environ.get("AEGORIA_INGEST_TOKEN", "")
    if not token:
        step("dashboard", "skipped, AEGORIA_INGEST_TOKEN is not set")
        return None
    try:
        response = client.post(
            f"{dashboard_url}/reports", json=combined, headers={"X-Aegoria-Token": token}, timeout=180.0
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        step("dashboard", f"refused the report ({exc.response.status_code}): {exc.response.text[:200]}")
    except httpx.HTTPError as exc:
        step("dashboard", f"not reachable at {dashboard_url} ({exc.__class__.__name__})")
    return None


# ---------------------------------------------------------------------------
# the two ways to run
# ---------------------------------------------------------------------------

def run_pipeline(
    rust_url: str = RUST_URL,
    ai_url: str = AI_URL,
    dashboard_url: str = DASHBOARD_URL,
    pdf_output: str | None = PDF_OUTPUT,
    skip_scan: bool = False,
    demo_mode: bool = False,
    report_file: str | None = None,
    log_files: list[str] | None = None,
    year: int | None = None,
    source: str | None = None,
) -> dict:
    """run once, from logs to stored report, and return every intermediate result."""
    with httpx.Client() as client:
        if log_files:
            rust_report = run_files(log_files, year)
        elif report_file:
            rust_report = load_report_file(report_file)
        elif demo_mode:
            rust_report = run_demo()
        else:
            rust_report = scan(client, rust_url, skip_scan)
        step("engine", f"{rust_report.get('events_processed', 0)} events, "
                       f"{len(rust_report.get('incidents') or [])} incidents, risk {rust_report.get('risk_score', 0)}")

        ai = analyze(client, ai_url, rust_report, learn=not log_files)
        step("ai", f"{ai.get('ai_threat_classification')}, score {ai.get('ai_threat_score')}, "
                   f"{len(ai.get('alerts') or [])} alerts")

        combined = merge(rust_report, ai, source if log_files else None)
        stored = store(client, dashboard_url, combined)
        if stored:
            step("dashboard", f"report #{stored['id']}, {stored.get('logs_ingested', 0)} new events, "
                              f"{stored.get('alerts_ingested', 0)} new alerts")

    pdf_path = None
    if pdf_output:
        pdf_path = generate_report_pdf(combined, pdf_output)
        step("pdf", pdf_path)
    return {
        "rust_report": rust_report,
        "ai_analysis": ai,
        "combined": combined,
        "dashboard_result": stored,
        "pdf_path": pdf_path,
    }


def watch(rust_url: str, ai_url: str, dashboard_url: str, rounds: int | None = None) -> None:
    """follow the engine's live stream until interrupted. rounds limits the updates, for tests."""
    version, waiting = "none", False
    with httpx.Client() as client:
        while rounds is None or rounds > 0:
            try:
                # also restarts the stream when the engine was restarted in between
                client.post(f"{rust_url}/stream/start", headers=service_auth(), timeout=10.0).raise_for_status()
                if not waiting:
                    step("watching", f"{rust_url}, stop with ctrl c")
                    waiting = True
                response = client.get(
                    f"{rust_url}/report",
                    params={"after": version, "wait": LONG_POLL_SECONDS},
                    headers=service_auth(),
                    timeout=LONG_POLL_SECONDS + 10,
                )
                response.raise_for_status()
                if response.status_code == 204:
                    continue
                report = response.json()
                ai = analyze(client, ai_url, report)
                stored = store(client, dashboard_url, merge(report, ai))
                # only moves on once it is stored, so nothing is lost while the dashboard restarts
                if stored:
                    version = response.headers["x-report-version"]
                    step("update", f"{report['events_processed']} events, {len(report.get('incidents') or [])} "
                                   f"incidents, risk {report['risk_score']}, {stored.get('alerts_ingested', 0)} new alerts")
                    if rounds is not None:
                        rounds -= 1
                    continue
            except httpx.HTTPError as exc:
                step("waiting", str(_engine_error(exc, rust_url)))
            except PipelineError as exc:
                step("waiting", str(exc))
            waiting = False
            time.sleep(3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="run the aegoria pipeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="use the engine's bundled sample logs")
    mode.add_argument("--watch", action="store_true", help="follow the logs and keep the dashboard up to date")
    mode.add_argument("--report-file", help="analyze a saved rust report")
    mode.add_argument("--logs", nargs="+", metavar="PATH",
                      help="analyze log files from elsewhere. the model does not learn from them")
    mode.add_argument("--skip-scan", action="store_true", help="use the engine's last report without a new scan")
    parser.add_argument("--rust-url", default=RUST_URL)
    parser.add_argument("--ai-url", default=AI_URL)
    parser.add_argument("--dashboard-url", default=DASHBOARD_URL)
    parser.add_argument("--pdf-output", default=PDF_OUTPUT)
    parser.add_argument("--year", type=int, help="with --logs: the year of the newest line, for old logs")
    parser.add_argument("--source", default="logs", help="with --logs: a short name the dashboard shows and removes them by")
    parser.add_argument("--no-pdf", action="store_true", help="do not write a pdf")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print("\n  aegoria\n")
    try:
        if args.watch:
            watch(args.rust_url, args.ai_url, args.dashboard_url)
        else:
            run_pipeline(
                rust_url=args.rust_url,
                ai_url=args.ai_url,
                dashboard_url=args.dashboard_url,
                pdf_output=None if args.no_pdf else args.pdf_output,
                skip_scan=args.skip_scan,
                demo_mode=args.demo,
                report_file=args.report_file,
                log_files=args.logs,
                year=args.year,
                source=args.source,
            )
    except PipelineError as exc:
        print(f"\n  stopped: {exc}\n")
        return 1
    except KeyboardInterrupt:
        print("\n  stopped\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

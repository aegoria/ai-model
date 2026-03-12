"""
pipeline_orchestrator.py
------------------------
Coordinates the full Aegoria pipeline:

  1. Trigger Rust engine scan     → POST http://localhost:3000/scan
  2. Retrieve full report         → GET  http://localhost:3000/report
     (fallback: run `aegoria-rust demo` CLI if scan returns 0 events)
  3. Send to AI analysis service  → POST http://localhost:5000/analyze
  4. Merge Rust + AI results
  5. Store in dashboard backend   → POST http://localhost:3001/reports
  6. Generate PDF report

Usage:
    python pipeline_orchestrator.py
    python pipeline_orchestrator.py --rust-url http://localhost:3000
    python pipeline_orchestrator.py --skip-scan
    python pipeline_orchestrator.py --demo       (use Rust CLI demo mode)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, os.path.dirname(__file__))

from report_pdf import generate_report_pdf

RUST_URL = "http://localhost:3000"
AI_URL = "http://localhost:5001"
DASHBOARD_URL = "http://localhost:3001"
PDF_OUTPUT = "reports/aegoria_final_report.pdf"

# Path to Rust engine binary (relative to aegoria project root)
RUST_BIN = None  # auto-detected


def banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def find_rust_binary() -> str | None:
    """Locate the aegoria-rust binary."""
    base = Path(__file__).resolve().parent.parent.parent / "aegoria-rust"
    for candidate in [
        base / "target" / "release" / "aegoria-rust",
        base / "target" / "debug" / "aegoria-rust",
    ]:
        if candidate.exists():
            return str(candidate)
    return None


def run_rust_demo() -> dict | None:
    """Run `aegoria-rust demo` CLI and capture the SecurityReport JSON."""
    rust_bin = find_rust_binary()
    if not rust_bin:
        print("  WARNING: aegoria-rust binary not found")
        return None

    rust_dir = str(Path(rust_bin).parent.parent.parent)
    print(f"  Running: {rust_bin} demo")
    try:
        result = subprocess.run(
            [rust_bin, "demo"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=rust_dir,
        )
        stdout = result.stdout.strip()
        if not stdout:
            print(f"  WARNING: Demo produced no output. stderr: {result.stderr[:200]}")
            return None

        # The demo prints the banner first, then JSON. Find the JSON start.
        json_start = stdout.find("{")
        if json_start == -1:
            print("  WARNING: No JSON found in demo output")
            return None

        report = json.loads(stdout[json_start:])
        print(f"  Demo report: {report.get('events_processed', 0)} events, "
              f"risk_score={report.get('risk_score', 0)}")
        return report
    except subprocess.TimeoutExpired:
        print("  WARNING: Demo timed out")
        return None
    except json.JSONDecodeError as e:
        print(f"  WARNING: Failed to parse demo JSON: {e}")
        return None
    except Exception as e:
        print(f"  WARNING: Demo failed: {e}")
        return None


def step_scan(client: httpx.Client, rust_url: str) -> dict | None:
    """Step 1: Trigger Rust engine scan."""
    banner("STEP 1: Triggering Rust telemetry scan")
    try:
        resp = client.post(f"{rust_url}/scan", timeout=60.0)
        resp.raise_for_status()
        result = resp.json()
        print(f"  Scan complete: {result.get('events_analyzed', 0)} events analyzed")
        print(f"  Risk score: {result.get('risk_score', 'N/A')}")
        print(f"  Risk level: {result.get('risk_level', 'N/A')}")
        return result
    except httpx.ConnectError:
        print("  WARNING: Rust engine not reachable — will use demo mode")
        return None
    except httpx.HTTPError as e:
        print(f"  WARNING: Scan failed: {e}")
        return None


def step_get_report(
    client: httpx.Client, rust_url: str, scan_result: dict | None
) -> dict:
    """Step 2: Retrieve full SecurityReport. Falls back to demo mode."""
    banner("STEP 2: Retrieving SecurityReport")

    # Try the API first
    try:
        resp = client.get(f"{rust_url}/report", timeout=30.0)
        resp.raise_for_status()
        report = resp.json()
        events = report.get("events_processed", 0)
        print(f"  Report timestamp: {report.get('timestamp', 'N/A')}")
        print(f"  Events processed: {events}")

        if events > 0:
            return report
        print("  Report has 0 events — falling back to demo mode")
    except httpx.HTTPError:
        print("  Rust API unavailable — falling back to demo mode")

    # Fallback: run demo CLI
    demo_report = run_rust_demo()
    if demo_report:
        return demo_report

    # Last resort: return the empty API report if we got one
    print("  WARNING: Using empty report (no demo data available)")
    return report if 'report' in dir() else {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system_health": "unknown",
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


def step_ai_analyze(client: httpx.Client, ai_url: str, report: dict) -> dict:
    """Step 3: Send report to AI analysis service."""
    banner("STEP 3: Running AI threat analysis")
    try:
        resp = client.post(f"{ai_url}/analyze", json=report, timeout=60.0)
        resp.raise_for_status()
        analysis = resp.json()
        print(f"  AI Threat Score:  {analysis.get('ai_threat_score', 'N/A')}")
        print(f"  Classification:   {analysis.get('ai_threat_classification', 'N/A')}")
        print(f"  Confidence:       {analysis.get('confidence_score', 'N/A')}")
        print(f"  MITRE Technique:  {analysis.get('primary_mitre_technique', 'N/A')}")
        print(f"  Alerts fired:     {len(analysis.get('alerts', []))}")
        return analysis
    except httpx.ConnectError:
        print("  ERROR: AI service not reachable at " + ai_url)
        print("  Start with: uvicorn drift_detector.api_server:app --port 5000")
        raise SystemExit(1)
    except httpx.HTTPError as e:
        print(f"  ERROR: AI analysis failed: {e}")
        raise SystemExit(1)


def step_merge(rust_report: dict, ai_analysis: dict) -> dict:
    """Step 4: Merge Rust report + AI analysis into combined report."""
    banner("STEP 4: Merging Rust + AI results")

    # Extract summary fields from AI for the report
    timeline = rust_report.get("attack_timeline", {})
    timeline_events = timeline.get("events", [])

    # Compute top source IPs and processes from timeline
    source_ips: dict[str, int] = {}
    processes: dict[str, int] = {}
    for ev in timeline_events:
        ip = ev.get("source_ip")
        if ip:
            source_ips[ip] = source_ips.get(ip, 0) + 1
        desc = ev.get("description", "")
        # Extract process names from descriptions
        for keyword in ["nmap", "ssh", "sudo", "bash", "powershell", "cmd"]:
            if keyword in desc.lower():
                processes[keyword] = processes.get(keyword, 0) + 1

    # Build timeline summary
    severity_counts: dict[str, int] = {}
    for ev in timeline_events:
        sev = str(ev.get("severity", "unknown")).lower()
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    combined = {
        "report_name": f"aegoria_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "summary": (
            f"Risk: {rust_report.get('risk_level', 'unknown')} "
            f"(score {rust_report.get('risk_score', 0)}), "
            f"AI: {ai_analysis.get('ai_threat_classification', 'unknown')} "
            f"(score {ai_analysis.get('ai_threat_score', 0)})"
        ),
        "risk_score": rust_report.get("risk_score", 0),
        "risk_level": rust_report.get("risk_level", "unknown"),
        "detected_threats": rust_report.get("detected_threats", {}),
        "correlation_findings": rust_report.get("correlation_findings", []),
        "attack_timeline": rust_report.get("attack_timeline", {}),
        "recommendations": rust_report.get("recommendations", []),
        "ai_analysis": ai_analysis,
        "event_distribution": rust_report.get("event_distribution", {}),
        "pipeline_metrics": rust_report.get("pipeline_metrics", {}),
        # Step 7 enrichment: summary fields for dashboard charts
        "timeline_summary": severity_counts,
        "top_source_ips": dict(sorted(source_ips.items(), key=lambda x: -x[1])[:10]),
        "top_attack_vectors": ai_analysis.get("top_attack_vectors", []),
        "most_common_processes": dict(sorted(processes.items(), key=lambda x: -x[1])[:10]),
    }
    print(f"  Combined report: {combined['report_name']}")
    print(f"  Timeline events: {len(timeline_events)}")
    return combined


def step_store_dashboard(
    client: httpx.Client, dashboard_url: str, combined: dict
) -> dict | None:
    """Step 5: Store combined report in dashboard backend."""
    banner("STEP 5: Storing report in dashboard")
    try:
        resp = client.post(
            f"{dashboard_url}/reports", json=combined, timeout=30.0
        )
        resp.raise_for_status()
        result = resp.json()
        print(f"  Stored report ID: {result.get('id', 'N/A')}")
        return result
    except httpx.ConnectError:
        print("  WARNING: Dashboard backend not reachable at " + dashboard_url)
        print("  (Report will still be saved as PDF)")
        return None
    except httpx.HTTPError as e:
        print(f"  WARNING: Could not store in dashboard: {e}")
        return None


def step_generate_pdf(
    rust_report: dict, ai_analysis: dict, output_path: str
) -> str:
    """Step 6: Generate PDF report."""
    banner("STEP 6: Generating PDF report")
    report_data = {
        "rust_report": rust_report,
        "ai_analysis": ai_analysis,
    }
    return generate_report_pdf(report_data, output_path)


def run_pipeline(
    rust_url: str = RUST_URL,
    ai_url: str = AI_URL,
    dashboard_url: str = DASHBOARD_URL,
    pdf_output: str = PDF_OUTPUT,
    skip_scan: bool = False,
    demo_mode: bool = False,
) -> dict:
    """Execute the full Aegoria pipeline."""
    banner("AEGORIA PIPELINE ORCHESTRATOR")
    print(f"  Rust engine:  {rust_url}")
    print(f"  AI service:   {ai_url}")
    print(f"  Dashboard:    {dashboard_url}")
    print(f"  PDF output:   {pdf_output}")
    if demo_mode:
        print("  Mode:         DEMO (using testdata)")

    client = httpx.Client()

    try:
        # Step 1: Scan
        scan_result = None
        if not skip_scan and not demo_mode:
            scan_result = step_scan(client, rust_url)

        # Step 2: Get report (with demo fallback)
        if demo_mode:
            banner("STEP 2: Running Rust demo with testdata")
            rust_report = run_rust_demo()
            if not rust_report:
                print("  ERROR: Demo mode failed — no testdata available")
                raise SystemExit(1)
        else:
            rust_report = step_get_report(client, rust_url, scan_result)

        # Step 3: AI analysis
        ai_analysis = step_ai_analyze(client, ai_url, rust_report)

        # Step 4: Merge
        combined = step_merge(rust_report, ai_analysis)

        # Step 5: Store in dashboard
        stored = step_store_dashboard(client, dashboard_url, combined)

        # Step 6: PDF
        pdf_path = step_generate_pdf(rust_report, ai_analysis, pdf_output)

        # Final summary
        banner("PIPELINE COMPLETE")
        print(f"  Risk Score:      {rust_report.get('risk_score', 0)}")
        print(f"  Risk Level:      {rust_report.get('risk_level', 'N/A')}")
        print(f"  Events:          {rust_report.get('events_processed', 0)}")
        print(f"  AI Threat Score: {ai_analysis.get('ai_threat_score', 'N/A')}")
        print(f"  Classification:  {ai_analysis.get('ai_threat_classification', 'N/A')}")
        print(f"  PDF Report:      {pdf_path}")
        if stored:
            print(f"  Dashboard ID:    {stored.get('id', 'N/A')}")
        print()

        return {
            "rust_report": rust_report,
            "ai_analysis": ai_analysis,
            "combined": combined,
            "dashboard_result": stored,
            "pdf_path": pdf_path,
        }

    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description="Aegoria Pipeline Orchestrator")
    parser.add_argument("--rust-url", default=RUST_URL, help="Rust engine URL")
    parser.add_argument("--ai-url", default=AI_URL, help="AI service URL")
    parser.add_argument("--dashboard-url", default=DASHBOARD_URL, help="Dashboard URL")
    parser.add_argument("--pdf-output", default=PDF_OUTPUT, help="PDF output path")
    parser.add_argument("--skip-scan", action="store_true", help="Skip scan, use existing report")
    parser.add_argument("--demo", action="store_true",
                        help="Use Rust CLI demo mode with testdata (no live logs needed)")
    args = parser.parse_args()

    run_pipeline(
        rust_url=args.rust_url,
        ai_url=args.ai_url,
        dashboard_url=args.dashboard_url,
        pdf_output=args.pdf_output,
        skip_scan=args.skip_scan,
        demo_mode=args.demo,
    )


if __name__ == "__main__":
    main()

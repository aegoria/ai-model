#!/usr/bin/env python3
"""
run_aegoria_demo.py
-------------------
One-command demo of the full Aegoria cybersecurity pipeline.

Runs the complete pipeline:
  1. Rust telemetry scan (with testdata fallback)
  2. AI threat analysis
  3. Store report in dashboard
  4. Generate PDF report
  5. Print summary

Usage:
    python run_aegoria_demo.py
    python run_aegoria_demo.py --demo      (force demo/testdata mode)
"""

import sys
import os

# Ensure imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "drift_detector"))

from drift_detector.pipeline_orchestrator import run_pipeline


def main():
    demo_mode = "--demo" in sys.argv

    print()
    print("  ╔═══════════════════════════════════════════════╗")
    print("  ║         AEGORIA SECURITY PLATFORM             ║")
    print("  ║      Observe. Detect. Protect.                ║")
    print("  ╚═══════════════════════════════════════════════╝")
    print()

    try:
        result = run_pipeline(demo_mode=demo_mode)
    except SystemExit:
        print("\n  Pipeline failed. Ensure all services are running:")
        print("    1. Rust engine:       cd aegoria-rust && cargo run")
        print("    2. AI service:        cd ai-model && python3 -m uvicorn drift_detector.api_server:app --port 5000")
        print("    3. Dashboard backend: cd aegoria-monitoring-dashboard/backend && npm run dev")
        print()
        return 1

    rust = result.get("rust_report", {})
    ai = result.get("ai_analysis", {})
    pdf = result.get("pdf_path", "N/A")
    stored = result.get("dashboard_result")

    print()
    print("  ┌─────────────────────────────────────────────┐")
    print("  │           AEGORIA SCAN COMPLETE              │")
    print("  ├─────────────────────────────────────────────┤")
    print(f"  │  Risk Score:       {rust.get('risk_score', 0):<25}│")
    print(f"  │  Risk Level:       {str(rust.get('risk_level', 'N/A')).upper():<25}│")
    print(f"  │  Events Analyzed:  {rust.get('events_processed', 0):<25}│")
    print(f"  │  AI Threat Score:  {ai.get('ai_threat_score', 'N/A'):<25}│")
    print(f"  │  Classification:   {str(ai.get('ai_threat_classification', 'N/A')):<25}│")
    print(f"  │  MITRE Technique:  {str(ai.get('primary_mitre_technique', 'N/A')):<25}│")
    print(f"  │  Confidence:       {str(ai.get('confidence_score', 'N/A')):<25}│")
    print("  ├─────────────────────────────────────────────┤")
    print(f"  │  Dashboard:        {'Stored (ID: ' + str(stored.get('id', '?')) + ')' if stored else 'Not stored':<25}│")
    print(f"  │  PDF Report:       {'Generated' if pdf != 'N/A' else 'Failed':<25}│")
    print("  └─────────────────────────────────────────────┘")
    print()
    if pdf != "N/A":
        print(f"  PDF: {pdf}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

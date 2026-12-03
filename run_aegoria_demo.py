#!/usr/bin/env python3
"""
run_aegoria_demo.py
-------------------
one command for the whole aegoria pipeline: rust scan (or demo data), ai analysis,
dashboard storage, pdf report and a short summary.

usage:
    python run_aegoria_demo.py
    python run_aegoria_demo.py --demo
    python run_aegoria_demo.py --report-file saved_report.json
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "drift_detector"))

from drift_detector.pipeline_orchestrator import PipelineError, build_parser, run_pipeline

HELP = """
  start the services first (one terminal each):
    aegoria-rust                  cargo run
    ai-model                      python -m uvicorn drift_detector.api_server:app --port 5001
    dashboard backend             npm run dev   (aegoria-monitoring-dashboard/backend)
"""


def main() -> int:
    args = build_parser().parse_args()
    print("\n  aegoria  /  observe. detect. protect.\n")

    try:
        result = run_pipeline(
            rust_url=args.rust_url,
            ai_url=args.ai_url,
            dashboard_url=args.dashboard_url,
            pdf_output=args.pdf_output,
            skip_scan=args.skip_scan,
            demo_mode=args.demo,
            report_file=args.report_file,
        )
    except PipelineError as exc:
        print(f"\n  pipeline stopped: {exc}\n{HELP}")
        return 1

    rust, ai = result["rust_report"], result["ai_analysis"]
    stored = result["dashboard_result"]
    rows = [
        ("risk score", rust.get("risk_score", 0)),
        ("risk level", str(rust.get("risk_level", "n/a"))),
        ("events", rust.get("events_processed", 0)),
        ("ai score", ai.get("ai_threat_score", "n/a")),
        ("class", ai.get("ai_threat_classification", "n/a")),
        ("mitre", ai.get("primary_mitre_technique") or "n/a"),
        ("dashboard", f"report #{stored['id']}" if stored else "not stored"),
        ("pdf", result["pdf_path"]),
    ]
    width = max(len(k) for k, _ in rows)
    for key, value in rows:
        print(f"  {key:<{width}}  {value}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

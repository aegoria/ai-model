"""rewrites fixtures/demo_report.json from a freshly built engine next to this repo."""
import json
from pathlib import Path

from conftest import ROOT  # noqa: F401, sets up the import path
from pipeline_orchestrator import run_demo

target = Path(__file__).parent / "fixtures" / "demo_report.json"
target.write_text(json.dumps(run_demo(), separators=(",", ":")), encoding="utf-8")
print(f"wrote {target}")

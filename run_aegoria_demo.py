#!/usr/bin/env python3
"""
the whole pipeline in one command: rust engine, ai analysis, dashboard, pdf.

    python run_aegoria_demo.py --demo      sample logs, the rust api does not need to run
    python run_aegoria_demo.py             scan the logs the engine is configured for
    python run_aegoria_demo.py --watch     stay running and follow them live
"""

import sys

from drift_detector.pipeline_orchestrator import main

if __name__ == "__main__":
    sys.exit(main())

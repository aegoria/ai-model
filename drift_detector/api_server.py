"""
api_server.py
-------------
http wrapper around `Analyst`. takes a report from the rust engine, returns the ai's view of it.

start from the ai-model folder:
    python -m uvicorn drift_detector.api_server:app --port 5001

model state lives next to this file, or in AEGORIA_AI_STATE, whatever the working directory is.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analysis import MODEL_VERSION, Analyst
from gate import Gate, check_token
from rust_adapter import timeline_events
from unified_engine import UnifiedEngine

MAX_TIMELINE_EVENTS = 20_000
log = logging.getLogger("uvicorn.error")


class Report(BaseModel):
    """a rust `SecurityReport`. only checked loosely, newer engines may send more."""

    risk_score: int | None = None
    risk_level: str | None = None
    attack_timeline: dict[str, Any] | None = None
    findings: list[dict[str, Any]] | None = None
    incidents: list[dict[str, Any]] | None = None

    model_config = ConfigDict(extra="allow")


def create_app(state_dir: str | None = None, token: str | None = None) -> FastAPI:
    state = state_dir or os.environ.get("AEGORIA_AI_STATE") or HERE
    token = check_token(os.environ.get("AEGORIA_SERVICE_TOKEN", "").strip() if token is None else token)
    analyst = Analyst(UnifiedEngine(
        health_dir=os.path.join(state, "primary_health"),
        alert_path=os.path.join(state, "alerts.jsonl"),
        output_dir=os.path.join(state, "scored_output"),
    ))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        analyst.save()  # what was learned since the last save

    app = FastAPI(title="aegoria ai analysis service", version=MODEL_VERSION, lifespan=lifespan)
    app.state.analyst = analyst
    app.add_middleware(Gate, token=token)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "service": "aegoria-ai",
            "version": MODEL_VERSION,
            "model": "ready" if analyst.engine.scorer.ready else "learning",
        }

    @app.post("/analyze")
    def analyze(report: Report, learn: bool = True):
        data = report.model_dump()
        if len(timeline_events(data)) > MAX_TIMELINE_EVENTS:
            raise HTTPException(413, f"at most {MAX_TIMELINE_EVENTS} timeline events are accepted")
        return analyst.analyze(data, learn)

    @app.get("/model/status")
    def model_status():
        return {**analyst.status(), "audits": analyst.engine.poison_detector.history()[-5:]}

    @app.post("/model/audit")
    def model_audit():
        return analyst.audit()

    @app.exception_handler(Exception)
    async def unexpected(_, exc: Exception):
        # the trace stays in the server log, the client gets a generic message
        log.error("request failed", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "ai analysis failed"})

    return app


def __getattr__(name: str):
    # uvicorn asks for `app`. made only then, so that importing this file does not start a model
    if name == "app":
        return create_app()
    raise AttributeError(name)

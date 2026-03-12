"""
api_server.py
-------------
FastAPI HTTP wrapper around the UnifiedEngine for integration with
the Aegoria pipeline. Receives Rust SecurityReport JSON and returns
AI-enriched threat analysis.

Start with:
    uvicorn drift_detector.api_server:app --host 0.0.0.0 --port 5001

Or from the drift_detector directory:
    uvicorn api_server:app --host 0.0.0.0 --port 5001
"""

from __future__ import annotations

import os
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))

from unified_engine import UnifiedEngine
from rust_adapter import convert_report_events

app = FastAPI(title="Aegoria AI Analysis Service", version="1.0.0")

# Initialize engine once at startup
engine = UnifiedEngine(
    health_dir="./primary_health",
    alert_path="./alerts.jsonl",
    output_dir="./scored_output",
)

MODEL_VERSION = "1.0.0"


class AnalyzeRequest(BaseModel):
    """Accepts the full Rust SecurityReport JSON."""
    timestamp: str | None = None
    system_health: str | Any = None
    events_processed: int | None = None
    risk_score: int | None = None
    risk_level: str | None = None
    pipeline_metrics: dict | None = None
    event_distribution: dict | None = None
    threat_tags_summary: list | None = None
    detected_threats: dict | None = None
    correlation_findings: list | None = None
    recommendations: list | None = None
    attack_timeline: dict | None = None

    class Config:
        extra = "allow"


def classify_threat(alerts: list[dict], risk_score: int | None) -> str:
    """Determine overall threat classification from alerts and risk score."""
    if not alerts and (risk_score or 0) < 20:
        return "benign"

    techniques = set()
    for a in alerts:
        techniques.update(a.get("techniques", []))

    if any(t.startswith("T1003") for t in techniques):
        return "credential_compromise"
    if any(t.startswith("T1059") for t in techniques):
        return "malicious_execution"
    if any(t.startswith("T1566") for t in techniques):
        return "phishing_attack"
    if any(t.startswith("T1543") or t.startswith("T1547") for t in techniques):
        return "persistence_mechanism"
    if any(t.startswith("T1070") for t in techniques):
        return "defense_evasion"
    if any(t.startswith("T1110") for t in techniques):
        return "brute_force_attack"
    if any(t.startswith("T1078") for t in techniques):
        return "valid_account_abuse"
    if any(t.startswith("T1046") for t in techniques):
        return "reconnaissance"
    if any(t.startswith("T1548") for t in techniques):
        return "privilege_escalation"

    if (risk_score or 0) >= 80:
        return "critical_threat"
    if (risk_score or 0) >= 50:
        return "elevated_threat"
    if (risk_score or 0) >= 20:
        return "suspicious_activity"

    return "unknown_anomaly"


def extract_primary_technique(alerts: list[dict], events: list[dict]) -> str | None:
    """Find the most significant MITRE technique from alerts and events."""
    techniques: list[str] = []
    for a in alerts:
        techniques.extend(a.get("techniques", []))
    # Also check enrichment metadata from adapter
    for ev in events:
        t = ev.get("_mitre_technique")
        if t:
            techniques.append(t)
    if not techniques:
        return None
    return Counter(techniques).most_common(1)[0][0]


def build_explanation(
    alerts: list[dict],
    events: list[dict],
    classification: str,
    risk_score: int | None,
) -> str:
    """Build a human-readable explanation of the threat analysis."""
    parts = []
    n_events = len(events)
    n_alerts = len(alerts)

    if n_events == 0:
        return "No events to analyze. System appears idle."

    parts.append(f"Analyzed {n_events} telemetry events.")

    if n_alerts > 0:
        parts.append(f"{n_alerts} alert(s) generated.")
        severities = Counter(a.get("severity", "UNKNOWN") for a in alerts)
        sev_parts = [f"{c} {s}" for s, c in severities.most_common()]
        parts.append(f"Severity breakdown: {', '.join(sev_parts)}.")

    # Describe the classification
    desc_map = {
        "brute_force_attack": "Pattern consistent with brute-force credential attacks.",
        "credential_compromise": "Evidence of credential theft or compromise detected.",
        "reconnaissance": "Network reconnaissance or scanning activity observed.",
        "privilege_escalation": "Unauthorized privilege escalation attempts detected.",
        "malicious_execution": "Suspicious code execution patterns identified.",
        "persistence_mechanism": "Adversary persistence mechanisms detected.",
        "defense_evasion": "Log tampering or defense evasion activity observed.",
        "phishing_attack": "Indicators of phishing-based initial access.",
        "command_and_control": "Command and control communication patterns detected.",
        "critical_threat": "Multiple high-severity indicators detected.",
        "elevated_threat": "Elevated threat level requiring investigation.",
        "suspicious_activity": "Low-confidence anomalies detected.",
        "benign": "No significant threats detected.",
    }
    if classification in desc_map:
        parts.append(desc_map[classification])

    # Add enrichment from event metadata
    event_classifications = Counter(
        ev.get("_classification") for ev in events if ev.get("_classification")
    )
    if len(event_classifications) > 1:
        vectors = [f"{c} ({n})" for c, n in event_classifications.most_common(3)]
        parts.append(f"Attack vectors: {', '.join(vectors)}.")

    return " ".join(parts)


def compute_attack_vectors(events: list[dict]) -> list[str]:
    """Extract unique attack vector types from converted events."""
    vectors = Counter(
        ev.get("_classification") for ev in events if ev.get("_classification")
    )
    return [v for v, _ in vectors.most_common(10)]


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "aegoria-ai", "version": MODEL_VERSION}


@app.post("/analyze")
def analyze_report(report: AnalyzeRequest):
    """
    Analyze a Rust SecurityReport and return AI-enriched results.

    1. Convert timeline events to ai-model format
    2. Process each event through UnifiedEngine
    3. Aggregate scores and classifications
    4. Return enriched analysis with explanation
    """
    try:
        report_dict = report.model_dump()
        events = convert_report_events(report_dict)

        fired_alerts = []
        scores = []

        for event in events:
            try:
                alert = engine.process_event(event)
                if alert is not None:
                    fired_alerts.append(alert.to_dict())
                    scores.append(alert.final_score)
            except Exception:
                # Skip individual event failures
                continue

        # Compute aggregate AI threat score
        if scores:
            ai_threat_score = round(max(scores), 4)
            confidence = round(sum(scores) / len(scores), 4)
        elif events:
            ai_threat_score = round(min((report.risk_score or 0) / 100, 1.0), 4)
            confidence = 0.5
        else:
            ai_threat_score = 0.0
            confidence = 0.0

        classification = classify_threat(fired_alerts, report.risk_score)

        # If no alerts but we have enrichment metadata, use that
        if classification in ("unknown_anomaly", "benign") and events:
            event_classifications = Counter(
                ev.get("_classification") for ev in events if ev.get("_classification")
            )
            if event_classifications:
                classification = event_classifications.most_common(1)[0][0]

        primary_technique = extract_primary_technique(fired_alerts, events)
        explanation = build_explanation(
            fired_alerts, events, classification, report.risk_score
        )
        attack_vectors = compute_attack_vectors(events)
        status = engine.model_status()

        return {
            "ai_threat_score": ai_threat_score,
            "ai_threat_classification": classification,
            "confidence_score": confidence,
            "model_version": MODEL_VERSION,
            "events_analyzed": len(events),
            "alerts": fired_alerts,
            "primary_mitre_technique": primary_technique,
            "explanation": explanation,
            "top_attack_vectors": attack_vectors,
            "detected_attack_type": classification,
            "model_status": status,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"AI analysis failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )

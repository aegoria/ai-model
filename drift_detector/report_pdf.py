"""
report_pdf.py
-------------
generates a professional pdf security report from the combined rust + ai analysis.

usage:
    from report_pdf import generate_report_pdf
    generate_report_pdf(combined_report, "reports/aegoria_final_report.pdf")
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable,
)


BLUE = colors.HexColor("#1978e5")
DARK = colors.HexColor("#1e293b")
RED = colors.HexColor("#ef4444")
AMBER = colors.HexColor("#f59e0b")
GREEN = colors.HexColor("#10b981")


def _risk_color(level: str) -> colors.Color:
    level = (level or "").lower()
    if level == "critical":
        return RED
    if level == "high":
        return colors.HexColor("#f97316")
    if level == "medium":
        return AMBER
    return GREEN


def _make_table(data: list, col_widths: list, header_color=BLUE) -> Table:
    t = Table(data, colWidths=col_widths)
    style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]
    t.setStyle(TableStyle(style_commands))
    return t


def generate_report_pdf(report: dict, output_path: str) -> str:
    """
    generate a professional pdf report from combined rust + ai analysis data.

    parameters
    ----------
    report : dict with keys:
        rust_report: the original `SecurityReport` from aegoria-rust
        ai_analysis: the ai enrichment result
    output_path : where to save the pdf

    returns the absolute path to the generated pdf.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"],
        fontSize=22, textColor=DARK, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading2"],
        fontSize=14, textColor=BLUE, spaceBefore=16, spaceAfter=8,
        borderWidth=0, borderPadding=0,
    ))
    styles.add(ParagraphStyle(
        name="SubSection", parent=styles["Heading3"],
        fontSize=11, textColor=DARK, spaceBefore=10, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="Body", parent=styles["Normal"],
        fontSize=9, leading=13, textColor=colors.HexColor("#475569"),
    ))
    styles.add(ParagraphStyle(
        name="BodyBold", parent=styles["Normal"],
        fontSize=9, leading=13, textColor=DARK,
        fontName="Helvetica-Bold",
    ))

    rust = report.get("rust_report", {})
    ai = report.get("ai_analysis", {})
    elements = []

    # ═══════════════════════════════════════════════════════════════
    # header
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("AEGORIA", styles["ReportTitle"]))
    elements.append(Paragraph("Security Intelligence Report", styles["Body"]))
    elements.append(Spacer(1, 2))
    gen_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    elements.append(Paragraph(
        f"Generated: {gen_time} | Engine: aegoria-rust v0.1.0 | "
        f"AI Model: v{ai.get('model_version', 'N/A')}",
        styles["Body"],
    ))
    elements.append(HRFlowable(width="100%", thickness=2, color=BLUE))
    elements.append(Spacer(1, 10))

    # ═══════════════════════════════════════════════════════════════
    # 1. system overview
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("1. System Overview", styles["Section"]))

    risk_score = rust.get("risk_score", 0)
    risk_level = str(rust.get("risk_level", "N/A"))
    rc = _risk_color(risk_level)

    overview_data = [
        ["Metric", "Value"],
        ["Report Timestamp", str(rust.get("timestamp", "N/A"))[:19]],
        ["System Health", str(rust.get("system_health", "N/A")).upper()],
        ["Events Processed", f"{rust.get('events_processed', 0):,}"],
    ]
    metrics = rust.get("pipeline_metrics", {})
    if metrics:
        eps = metrics.get("events_per_second", 0)
        latency = metrics.get("pipeline_latency_ms", 0)
        overview_data.append(["Processing Speed", f"{eps:,.1f} events/sec"])
        overview_data.append(["Pipeline Latency", f"{latency:,} ms"])

    elements.append(_make_table(overview_data, [3 * inch, 3.5 * inch]))
    elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 2. risk score summary
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("2. Risk Score Summary", styles["Section"]))

    risk_data = [
        ["Indicator", "Value"],
        ["Risk Score", f"{risk_score} / 100"],
        ["Risk Level", risk_level.upper()],
        ["AI Threat Score", str(ai.get("ai_threat_score", "N/A"))],
        ["AI Classification", str(ai.get("ai_threat_classification", "N/A")).replace("_", " ").title()],
        ["AI Confidence", f"{(ai.get('confidence_score', 0) * 100):.0f}%"],
    ]
    technique = ai.get("primary_mitre_technique")
    if technique:
        risk_data.append(["Primary MITRE Technique", technique])

    elements.append(_make_table(risk_data, [3 * inch, 3.5 * inch]))
    elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 3. threat intelligence
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("3. Threat Intelligence", styles["Section"]))

    # ai explanation
    explanation = ai.get("explanation", "")
    if explanation:
        elements.append(Paragraph(explanation, styles["Body"]))
        elements.append(Spacer(1, 8))

    threats = rust.get("detected_threats", {})
    if threats:
        threat_data = [["Threat Category", "Count / Detail"]]
        threat_data.append(["Failed Login Bursts", str(threats.get("failed_login_bursts", 0))])
        threat_data.append(["Privilege Escalations", str(threats.get("privilege_escalations", 0))])

        procs = threats.get("suspicious_processes", [])
        threat_data.append(["Suspicious Processes", ", ".join(procs) if procs else "None"])
        net = threats.get("network_anomalies", [])
        threat_data.append(["Network Anomalies", ", ".join(net) if net else "None"])

        elements.append(_make_table(threat_data, [3 * inch, 3.5 * inch]))
    else:
        elements.append(Paragraph("No specific threats detected in this scan.", styles["Body"]))

    # top alerts
    ai_alerts = ai.get("alerts", [])
    if ai_alerts:
        elements.append(Spacer(1, 8))
        elements.append(Paragraph("Top AI Alerts", styles["SubSection"]))
        alert_data = [["Severity", "Source", "Entity", "Score", "Techniques"]]
        for a in ai_alerts[:10]:
            alert_data.append([
                a.get("severity", "N/A"),
                a.get("source", "N/A"),
                a.get("entity_name", "N/A"),
                f"{a.get('final_score', 0):.3f}",
                ", ".join(a.get("techniques", []))[:30] or "N/A",
            ])
        elements.append(_make_table(
            alert_data,
            [0.9 * inch, 1.2 * inch, 1.5 * inch, 0.8 * inch, 2.1 * inch],
        ))
    elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 4. attack timeline
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("4. Attack Timeline", styles["Section"]))
    timeline = rust.get("attack_timeline", {})
    timeline_events = timeline.get("events", [])
    if timeline_events:
        elements.append(Paragraph(
            f"{len(timeline_events)} security events recorded in the attack timeline.",
            styles["Body"],
        ))
        elements.append(Spacer(1, 6))
        tl_data = [["Time", "Type", "Severity", "Description"]]
        for ev in timeline_events[:25]:
            desc = str(ev.get("description", ""))
            if len(desc) > 70:
                desc = desc[:67] + "..."
            tl_data.append([
                str(ev.get("timestamp", ""))[:19],
                str(ev.get("event_type", "")),
                str(ev.get("severity", "")),
                desc,
            ])
        elements.append(_make_table(
            tl_data,
            [1.3 * inch, 1.1 * inch, 0.7 * inch, 3.4 * inch],
        ))
        if len(timeline_events) > 25:
            elements.append(Paragraph(
                f"... and {len(timeline_events) - 25} more events.",
                styles["Body"],
            ))
    else:
        elements.append(Paragraph("No attack timeline events recorded.", styles["Body"]))
    elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 5. event distribution
    # ═══════════════════════════════════════════════════════════════
    dist = rust.get("event_distribution", {})
    if dist:
        elements.append(Paragraph("5. Event Distribution", styles["Section"]))
        dist_data = [["Event Type", "Count", "Percentage"]]
        total = sum(dist.values()) or 1
        for k, v in sorted(dist.items(), key=lambda x: -x[1]):
            pct = f"{v / total * 100:.1f}%"
            dist_data.append([str(k), str(v), pct])
        elements.append(_make_table(
            dist_data,
            [3 * inch, 1.5 * inch, 2 * inch],
        ))
        elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 6. correlation findings
    # ═══════════════════════════════════════════════════════════════
    findings = rust.get("correlation_findings", [])
    if findings:
        elements.append(Paragraph("6. Correlation Findings", styles["Section"]))
        for f in findings:
            elements.append(Paragraph(f"  - {f}", styles["Body"]))
        elements.append(Spacer(1, 12))

    # ═══════════════════════════════════════════════════════════════
    # 7. security recommendations
    # ═══════════════════════════════════════════════════════════════
    elements.append(Paragraph("7. Security Recommendations", styles["Section"]))
    recs = list(rust.get("recommendations", []))
    for alert in ai_alerts:
        for rec in alert.get("recommended_actions", []):
            if rec not in recs:
                recs.append(rec)

    if recs:
        for i, r in enumerate(recs, 1):
            elements.append(Paragraph(f"  {i}. {r}", styles["Body"]))
    else:
        elements.append(Paragraph("No specific recommendations at this time.", styles["Body"]))
    elements.append(Spacer(1, 16))

    # ═══════════════════════════════════════════════════════════════
    # footer
    # ═══════════════════════════════════════════════════════════════
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(
        f"Aegoria Cybersecurity Platform | Report generated {gen_time} | "
        "This report is confidential.",
        ParagraphStyle("Footer", parent=styles["Normal"], fontSize=7,
                        textColor=colors.HexColor("#94a3b8")),
    ))

    # build
    doc.build(elements)
    abs_path = os.path.abspath(output_path)
    print(f"  PDF report saved -> {abs_path}")
    return abs_path

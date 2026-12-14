"""
report_pdf.py
-------------
the pdf version of a report: what happened, how sure we are, and what to do, in that order.

log text ends up in this document, and attackers decide what is in their log lines. everything is
escaped before it reaches reportlab, which would otherwise read it as markup.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#161614")
SOFT = colors.HexColor("#6b6963")
LINE = colors.HexColor("#d9d7d0")
# the console's severity scale, dark enough to read on paper
SEVERITY = {
    "critical": colors.HexColor("#d3261b"),
    "high": colors.HexColor("#b13b33"),
    "medium": colors.HexColor("#8a3530"),
    "low": SOFT,
    "info": SOFT,
}
WIDTH = A4[0] - 40 * mm - 12    # the page frame has 6pt of padding on each side
MAX_TIMELINE = 40
MAX_INCIDENTS = 20

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9, leading=13, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=10, textColor=SOFT)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=7.5, leading=10)
TITLE = ParagraphStyle("title", parent=BODY, fontSize=24, leading=28)
HEAD = ParagraphStyle("head", parent=BODY, fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=18, spaceAfter=6, keepWithNext=1)
INCIDENT = ParagraphStyle("incident", parent=BODY, fontName="Helvetica-Bold", fontSize=10.5, leading=14)
SCORE = ParagraphStyle("score", parent=BODY, fontSize=44, leading=48)


def _text(value, limit: int = 400) -> str:
    """safe for a paragraph. the built in fonts are latin 1 only, the rest becomes a question mark."""
    text = " ".join(str("" if value is None else value).split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return escape(text.encode("latin-1", "replace").decode("latin-1"))


def _time(value, pattern: str = "%Y-%m-%d %H:%M:%S") -> str:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime(pattern)
    except ValueError:
        return _text(value, 25) or "-"


def _severity(value) -> str:
    name = str(value or "info").lower()
    colour = SEVERITY.get(name, SOFT).hexval().replace("0x", "#")
    return f'<font color="{colour}">{_text(name, 12)}</font>'


def _table(rows: list[list], widths: list[float], head: bool = True) -> Table:
    table = Table(rows, colWidths=[w * WIDTH for w in widths], repeatRows=1 if head else 0, hAlign="LEFT")
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if head:
        style.append(("LINEBELOW", (0, 0), (-1, 0), 0.8, INK))
    table.setStyle(TableStyle(style))
    return table


def _summary(report: dict, ai: dict) -> list:
    level = report.get("risk_level") or "unknown"
    facts = [
        ("events", f"{int(report.get('events_processed') or 0):,}"),
        ("incidents", len(report.get("incidents") or [])),
        ("ai verdict", str(ai.get("ai_threat_classification") or "-").replace("_", " ")),
        ("ai score", f"{float(ai.get('ai_threat_score') or 0):.2f}"),
        ("confidence", f"{float(ai.get('confidence_score') or 0):.0%}"),
    ]
    left = [
        Paragraph(f'{_text(report.get("risk_score", 0))}<font size="12" color="#6b6963"> / 100</font>', SCORE),
        Paragraph(f"risk: {_severity(level)}", BODY),
    ]
    right = _table([[Paragraph(_text(k), SMALL), Paragraph(_text(v), BODY)] for k, v in facts], [0.17, 0.38], head=False)
    layout = Table([[left, right]], colWidths=[0.45 * WIDTH, 0.55 * WIDTH], hAlign="LEFT")
    layout.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    out = [layout, Spacer(1, 10)]
    if ai.get("explanation"):
        out.append(Paragraph(_text(ai["explanation"], 900), BODY))
    return out


def _incident(incident: dict, findings: dict[str, dict], view: dict) -> list:
    span = f"{_time(incident.get('first_seen'), '%b %d %H:%M')} to {_time(incident.get('last_seen'), '%b %d %H:%M')} utc"
    facts = [span, f"score {incident.get('score')}", "hosts " + ", ".join(incident.get("hosts") or ["-"])]
    if incident.get("source_ips"):
        facts.append("from " + ", ".join(incident["source_ips"]))
    head = [
        Paragraph(f"{_severity(incident.get('severity'))} &nbsp; {_text(incident.get('title'))}", INCIDENT),
        Paragraph(_text(" / ".join(facts)), SMALL),
        Spacer(1, 4),
    ]
    steps = [findings[i] for i in incident.get("finding_ids") or [] if i in findings]
    rows = [[Paragraph(h, SMALL) for h in ("time", "what happened", "technique")]]
    for f in steps[:12]:
        rows.append([
            Paragraph(_time(f.get("first_seen"), "%H:%M:%S"), MONO),
            Paragraph(f"{_text(f.get('title'))}<br/><font size='7.5' color='#6b6963'>{_text(f.get('description'), 220)}</font>", BODY),
            Paragraph(f"{_text(f.get('technique'))} {_text(f.get('technique_name'))}", SMALL),
        ])
    out = [KeepTogether(head + [_table(rows[:3], [0.12, 0.6, 0.28])])]
    if len(rows) > 3:
        out.append(_table(rows[3:], [0.12, 0.6, 0.28], head=False))
    reasons = [r.get("feature", "") for r in view.get("reasons") or []]
    if view.get("model_agrees") and reasons:
        out += [Spacer(1, 4), Paragraph(
            f"the model agrees: {view.get('unusual_events')} of {view.get('events_checked')} events are unusual here "
            f"({_text(', '.join(reasons))}).", SMALL)]
    for number, advice in enumerate((incident.get("recommendations") or [])[:4], 1):
        out += [Spacer(1, 2), Paragraph(f"{number}. {_text(advice)}", BODY)]
    out.append(Spacer(1, 16))
    return out


def _timeline(report: dict) -> list[tuple[dict, int]]:
    """everything from medium up, with runs of the same thing on the same host counted as one."""
    grouped: dict[tuple, list] = {}
    for e in (report.get("attack_timeline") or {}).get("events") or []:
        if str(e.get("severity")).lower() not in ("medium", "high", "critical"):
            continue
        # per hour, so an attack that comes back the next day is listed again
        key = (e.get("hostname"), e.get("description"), str(e.get("timestamp"))[:13])
        entry = grouped.setdefault(key, [e, 0])
        entry[1] += int(e.get("repeat_count") or 1)
    return [(e, count) for e, count in grouped.values()]


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(SOFT)
    canvas.drawString(20 * mm, 11 * mm, "aegoria security report")
    canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"page {doc.page}")
    canvas.restoreState()


def generate_report_pdf(report: dict, output_path: str) -> str:
    """write the merged report (rust fields plus `ai_analysis`) as a pdf, returns its absolute path."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ai = report.get("ai_analysis") or {}
    findings = {f.get("id"): f for f in report.get("findings") or []}
    views = {v.get("incident_id"): v for v in ai.get("incidents") or []}
    incidents = report.get("incidents") or []

    out: list = [
        Paragraph("security report", TITLE),
        Paragraph(f"{_time(report.get('generated_at') or report.get('timestamp'))} utc / {_text(report.get('report_name'))}", SMALL),
        Spacer(1, 8),
        HRFlowable(width="100%", thickness=0.8, color=INK),
        Spacer(1, 12),
        *_summary(report, ai),
        Paragraph("incidents", HEAD),
    ]
    if not incidents:
        out.append(Paragraph("no incidents were found.", BODY))
    for incident in incidents[:MAX_INCIDENTS]:
        out += _incident(incident, findings, views.get(incident.get("id"), {}))
    if len(incidents) > MAX_INCIDENTS:
        out.append(Paragraph(f"{len(incidents) - MAX_INCIDENTS} less serious incidents are in the dashboard.", SMALL))

    alone = [a for a in ai.get("alerts") or [] if a.get("source") == "MODEL"]
    if alone:
        out.append(Paragraph("unusual, but no rule matched", HEAD))
        out += [Paragraph(f"{_text(a.get('title'))}: {_text(a.get('description'))}", BODY) for a in alone[:10]]

    rows = _timeline(report)
    if rows:
        shown = rows[:MAX_TIMELINE]
        table = [[Paragraph(h, SMALL) for h in ("time (utc)", "severity", "host", "event")]]
        for e, count in shown:
            times = f" ({count} times)" if count > 1 else ""
            table.append([
                Paragraph(_time(e.get("timestamp"), "%b %d %H:%M:%S"), MONO),
                Paragraph(_severity(e.get("severity")), SMALL),
                Paragraph(_text(e.get("hostname"), 40), SMALL),
                Paragraph(_text(e.get("description"), 160) + times, SMALL),
            ])
        out += [Paragraph("timeline", HEAD), _table(table, [0.18, 0.1, 0.18, 0.54])]
        if len(rows) > MAX_TIMELINE:
            out += [Spacer(1, 4), Paragraph(f"{len(rows) - MAX_TIMELINE} more entries are in the dashboard.", SMALL)]

    SimpleDocTemplate(
        output_path, pagesize=A4, topMargin=18 * mm, bottomMargin=20 * mm, leftMargin=20 * mm, rightMargin=20 * mm,
        title="aegoria security report", author="aegoria",
    ).build(out, onFirstPage=_footer, onLaterPages=_footer)
    return os.path.abspath(output_path)

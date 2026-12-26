"""
secondary/poison_detector.py
----------------------------
was the live model tampered with? model_health.py tests it on known attacks after every training. this
runs as soon as it has become blind to them, and once a week in any case. the verdicts:

  POISONED   it is blind to them. it stops learning and goes back to an older copy
  WATCH      worth a look, nothing is changed
  CLEAN      nothing found. a model that was stopped learns again

for WATCH it looks at more than the test, each as a signal from 0 to 1:

  canary_trend        do the scores of the known attacks fall from day to day?
  score_suppression   do ordinary events score lower than the week before?
  sensitivity_delta   how does it compare with a copy from its first good day?

these move by themselves on some logs, so they never change anything. ARCHITECTURE.md has the numbers.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from primary.model_health import CANARY_EVENTS, HEALTHY, KEEP_TESTS, ModelHealth
from primary.realtime_scorer import RealtimeScorer
from storage import append_line, read_lines

EVERY = timedelta(days=7)
WEIGHTS = {"canary_trend": 0.5, "score_suppression": 0.3, "sensitivity_delta": 0.2}
WATCH = 0.40            # the signals together, by weight


class PoisonDetector:
    def __init__(self, health: ModelHealth):
        self.health = health
        self._log = health.folder / "poison_audit_log.jsonl"
        self._reference = health.folder / "reference_model.json"    # never replaced once it is there

    def due(self) -> bool:
        history = self.history()
        return self.health.grown and (
            not history or datetime.fromisoformat(history[-1]["audited_at"]) < datetime.now(timezone.utc) - EVERY
        )

    def audit(self) -> dict:
        """looks at the model, acts on what it finds, and returns the result. every result is logged."""
        health, findings, actions = self.health, [], []
        if not health.grown:
            findings.append("the model has seen too little to tell its first steps from tampering")
            return self._record("CLEAN", 0.0, {}, findings, actions)

        first = self._first_copy(findings)
        signals = {
            "canary_trend": self._trend(findings), "score_suppression": self._suppression(findings),
            "sensitivity_delta": self._delta(first, findings) if first else 0.0,
        }
        score = sum(WEIGHTS[name] * signal for name, signal in signals.items())
        if health.blind:
            findings.append(f"the known attacks scored {np.mean(health.tests):.2f} on average over its last {KEEP_TESTS} trainings")
            health.freeze(f"it no longer recognizes known attacks: {'; '.join(findings)}")
            name = health.rollback()
            actions += ["the model stopped learning", f"it went back to {name}" if name else "there is no older copy to go back to"]
            return self._record("POISONED", 1.0, signals, findings, actions)

        if health.is_frozen:
            health.unfreeze()
            actions.append("the model learns again")
        if health.tests[-1] >= HEALTHY and not self._reference.exists():
            health.scorer.save(self._reference)
            actions.append("kept a copy to compare with from now on")
        return self._record("WATCH" if score >= WATCH else "CLEAN", score, signals, findings, actions)

    def _record(self, verdict: str, score: float, signals: dict, findings: list[str], actions: list[str]) -> dict:
        now = datetime.now(timezone.utc)
        result = {
            "audit_date": now.date().isoformat(), "audited_at": now.isoformat(), "verdict": verdict,
            "poison_score": round(score, 4), "signals": {k: round(v, 4) for k, v in signals.items()},
            "findings": findings, "actions": actions,
        }
        append_line(self._log, result)
        return result

    def history(self) -> list[dict]:
        # versions before this one wrote only the day
        return [{"audited_at": f"{e['audit_date']}T00:00:00+00:00", **e} for e in read_lines(self._log)]

    # ------------------------------------------------------------------
    # the three signals
    # ------------------------------------------------------------------

    def _trend(self, findings: list[str]) -> float:
        days = self.health.canary_days[-7:]
        if len(days) < 7:   # the score moves up and down by itself, a few days are no trend
            return 0.0
        averages = [d["mean_canary_score"] for d in days]
        slope = float(np.polyfit(np.arange(len(averages)), averages, 1)[0])
        if slope < -0.005:
            findings.append(f"the known attacks score {-slope:.3f} lower every day, {averages[0]:.2f} before and {averages[-1]:.2f} now")
        return float(np.clip(-slope / 0.05, 0, 1))

    def _suppression(self, findings: list[str]) -> float:
        days = [d["hist"] for d in self.health.score_days[-14:]]
        if len(days) < 7:
            return 0.0
        half = len(days) // 2
        before, now = (np.cumsum(np.sum(part, axis=0)) for part in (days[:half], days[half:]))
        # how much of the traffic moved to lower scores. scores that rise are attacks, not tampering
        moved = float(np.max(now / now[-1] - before / before[-1]))
        if moved > 0.15:
            findings.append(f"{moved:.0%} of the events score lower than the week before")
        return float(np.clip(moved, 0, 1))

    def _first_copy(self, findings: list[str]) -> RealtimeScorer | None:
        if not self._reference.exists():
            return None
        try:
            return RealtimeScorer.load(self._reference)
        except ValueError as problem:
            findings.append(f"the copy to compare with cannot be used: {problem}")
            return None

    def _delta(self, first: RealtimeScorer, findings: list[str]) -> float:
        results = first.score_many(CANARY_EVENTS, [False] * len(CANARY_EVENTS))
        before, now = float(np.mean([r["anomaly_score"] for r in results])), float(np.mean(self.health.tests))
        drop = before - now
        if drop > 0.10:
            findings.append(f"the known attacks score {now:.2f} lately, its first good copy gives them {before:.2f}")
        return float(np.clip(drop / 0.25, 0, 1))

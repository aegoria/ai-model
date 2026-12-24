"""
secondary/poison_detector.py
-----------------------------
the secondary model's weekly audit of the primary model's integrity.

the problem it solves
---------------------
the primary model learns continuously from incoming events.  an attacker
who can influence what events the endpoint sends - or who can inject
synthetic "normal" events - can slowly shift the primary's decision
boundary so that genuinely malicious patterns score low (below the alert
threshold) and are silently ignored.

this is called model poisoning or a slow-burn adversarial attack.
it is specifically called out in section 11 of the project spec:
  "an adversary slowly feeds manipulated data into the system so that
   the model eventually learns incorrect patterns and stops detecting
   malicious behavior."

how this detector works
-----------------------
it runs every sunday (weekly) and applies four independent tests against
evidence accumulated over the past 7 days.  each test produces a signal
on a 0-1 scale.  the signals are combined into a poison score and a
verdict is issued.

test 1 - canary score trend
  the primary scores a fixed set of known-bad synthetic events every day.
  a healthy model should consistently score these high (>= 0.65).
  we fit a linear regression over the 7-day canary mean scores.
  a negative slope (falling trend) is the clearest sign of poisoning.

  signal = normalised negative slope.  flat or rising → 0.  steep drop → 1.

test 2 - score distribution suppression
  every day the primary scores all real events.  we keep the percentile
  distribution (p25/p50/p75/p95) of those scores.
  if the distribution is shifting left - i.e. scores are systematically
  lower than the week before - the model is becoming desensitised.

  signal = ks statistic comparing this week's score histogram to the
           reference histogram from 2 weeks ago.

test 3 - training buffer contamination
  we inspect the raw feature vectors sitting in the primary's training
  buffer right now.  we check what fraction of them exhibit feature
  combinations that look like known-bad patterns:
    - high suspicious-token density (feature index 8) + encoded flag (9)
    - off-hours flag (14) + privileged event (3)

  if a large fraction of the buffer looks like attacker-style events but
  they're being treated as training data for "normal", something is wrong.

  signal = fraction of buffer rows above the suspicion threshold.

test 4 - sensitivity delta (reference model comparison)
  on the first healthy run we save a reference copy of the scorer.
  we re-score the canary events with both the current model and the
  reference model, and compute the mean score difference.
  a large negative delta (current << reference) signals desensitisation.

  signal = normalised negative delta.

verdict table
-------------
  poison score  verdict       action
  0.00 - 0.19   clean         log result, nothing to do
  0.20 - 0.39   watch         alert security team, increase daily check frequency
  0.40 - 0.64   suspicious    freeze primary learning, alert with full report
  0.65 - 1.00   poisoned      freeze + rollback primary, critical alert

rollback strategy
-----------------
  the detector rolls back to the most recent snapshot that was taken
  before the first day where canary scores began declining.  this avoids
  rolling back to a snapshot that is itself already partially poisoned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------

VERDICT_WATCH       = 0.20
VERDICT_SUSPICIOUS  = 0.40
VERDICT_POISONED    = 0.65

# feature indices in the 29-dim primary feature vector
IDX_SUSP_TOKENS     = 8    # normalised suspicious token count
IDX_ENCODED         = 9    # encoded payload flag
IDX_OFF_HOURS       = 14   # off-hours flag
IDX_IS_PRIV         = 3    # privileged event flag
IDX_IS_FAILED       = 4    # failed logon flag


# ---------------------------------------------------------------------------
# audit result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PoisonAuditResult:
    audit_date:         str
    verdict:            str          # clean / watch / suspicious / poisoned
    poison_score:       float        # combined signal [0-1]

    # individual test signals [0-1]
    canary_trend_signal:      float
    suppression_signal:       float
    contamination_signal:     float
    sensitivity_delta_signal: float

    # human-readable findings
    findings:           list[str]    = field(default_factory=list)
    recommended_actions: list[str]   = field(default_factory=list)

    # raw evidence
    canary_scores_week: list[float]  = field(default_factory=list)
    canary_slope:       float        = 0.0
    rollback_triggered: bool         = False
    rollback_snapshot:  str | None   = None

    def to_dict(self) -> dict:
        return {
            "audit_date":              self.audit_date,
            "verdict":                 self.verdict,
            "poison_score":            round(self.poison_score, 4),
            "signals": {
                "canary_trend":        round(self.canary_trend_signal, 4),
                "score_suppression":   round(self.suppression_signal, 4),
                "buffer_contamination": round(self.contamination_signal, 4),
                "sensitivity_delta":   round(self.sensitivity_delta_signal, 4),
            },
            "findings":                self.findings,
            "recommended_actions":     self.recommended_actions,
            "canary_slope":            round(self.canary_slope, 5),
            "canary_scores_week":      [round(s, 4) for s in self.canary_scores_week],
            "rollback_triggered":      self.rollback_triggered,
            "rollback_snapshot":       self.rollback_snapshot,
        }

    def print_report(self) -> None:
        width = 58
        sev_icon = {"CLEAN": "✓", "WATCH": "▲",
                    "SUSPICIOUS": "◆", "POISONED": "🔴"}.get(self.verdict, "?")
        print(f"\n{'═' * width}")
        print(f"  WEEKLY POISON AUDIT  -  {self.audit_date}")
        print(f"{'═' * width}")
        print(f"  Verdict      : {sev_icon} {self.verdict}")
        print(f"  Poison score : {self.poison_score:.3f}")
        print(f"{'─' * width}")
        print(f"  Signals:")
        print(f"    Canary trend        : {self.canary_trend_signal:.3f}  "
              f"(slope={self.canary_slope:+.4f}/day)")
        print(f"    Score suppression   : {self.suppression_signal:.3f}")
        print(f"    Buffer contamination: {self.contamination_signal:.3f}")
        print(f"    Sensitivity delta   : {self.sensitivity_delta_signal:.3f}")
        if self.findings:
            print(f"{'─' * width}")
            print(f"  Findings:")
            for f in self.findings:
                print(f"    • {f}")
        if self.recommended_actions:
            print(f"{'─' * width}")
            print(f"  Actions:")
            for a in self.recommended_actions:
                print(f"    → {a}")
        if self.rollback_triggered:
            print(f"{'─' * width}")
            print(f"  ✓ Rollback completed → {self.rollback_snapshot}")
        print(f"{'═' * width}\n")


# ---------------------------------------------------------------------------
# `PoisonDetector`
# ---------------------------------------------------------------------------

class PoisonDetector:
    """
    weekly secondary model audit of the primary model's integrity.

    parameters
    ----------
    health          : `ModelHealth` instance wrapping the primary scorer
    audit_log_path  : where to persist past audit results (.jsonl)
    ref_snapshot_path : where to save the reference (pre-poisoning) snapshot
    """

    def __init__(
        self,
        health,
        audit_log_path:    str = "./primary_health/poison_audit_log.jsonl",
        ref_snapshot_path: str = "./primary_health/reference_snapshot.json",
    ):
        self.health            = health
        self.audit_log_path    = Path(audit_log_path)
        self.ref_snapshot_path = Path(ref_snapshot_path)
        self._ref_scorer       = None   # loaded lazily

        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # main entry point - called once per week
    # ------------------------------------------------------------------

    def run_weekly_audit(self) -> PoisonAuditResult:
        """
        run the full four-test poison audit.
        applies freeze/rollback automatically based on verdict.

        returns a `PoisonAuditResult` with the full diagnosis.
        """
        today = datetime.now(timezone.utc).date().isoformat()
        print(f"\n[PoisonDetector] Weekly audit starting - {today}")

        findings = []
        actions  = []

        # a reference taken from an untrained model would make every later one look fine
        if not self.health.scorer.ready:
            result = PoisonAuditResult(
                audit_date=today, verdict="CLEAN", poison_score=0.0, canary_trend_signal=0.0,
                suppression_signal=0.0, contamination_signal=0.0, sensitivity_delta_signal=0.0,
                findings=["The model is still learning what is normal, nothing to audit yet."],
            )
            self._append_audit_log(result)
            return result

        # ── save a reference snapshot on first ever run ────────────────
        if not self._load_reference():
            self.health.take_snapshot("reference")
            # save a separate reference copy that we never overwrite
            self.health.scorer.save(str(self.ref_snapshot_path))
            print(f"  [PoisonDetector] Reference snapshot saved (first run).")
            # first run: nothing to compare against - return clean
            result = PoisonAuditResult(
                audit_date             = today,
                verdict                = "CLEAN",
                poison_score           = 0.0,
                canary_trend_signal    = 0.0,
                suppression_signal     = 0.0,
                contamination_signal   = 0.0,
                sensitivity_delta_signal = 0.0,
                findings               = ["First run - reference snapshot established."],
                recommended_actions    = [],
            )
            self._append_audit_log(result)
            result.print_report()
            return result

        # ── pull evidence ──────────────────────────────────────────────
        canary_ledger = self.health.get_canary_ledger(last_n_days=7)
        score_ledger  = self.health.get_score_ledger(last_n_days=14)  # 2 weeks for comparison
        buffer        = self.health.get_buffer_snapshot()

        # ── test 1: canary trend ───────────────────────────────────────
        sig1, slope, canary_week = self._test_canary_trend(canary_ledger, findings)

        # ── test 2: score distribution suppression ────────────────────
        sig2 = self._test_score_suppression(score_ledger, findings)

        # ── test 3: training buffer contamination ─────────────────────
        sig3 = self._test_buffer_contamination(buffer, findings)

        # ── test 4: sensitivity delta vs reference model ──────────────
        sig4 = self._test_sensitivity_delta(findings)

        # ── combine signals ───────────────────────────────────────────
        # weighted: canary trend is the most reliable signal
        poison_score = float(
            0.40 * sig1 +
            0.25 * sig2 +
            0.20 * sig3 +
            0.15 * sig4
        )

        # the other signals need days of history and can only hint. a model that no longer
        # recognizes known attacks is proof on its own, whatever the average says
        if sig4 >= 0.8:
            poison_score = max(poison_score, VERDICT_SUSPICIOUS)

        # ── verdict ───────────────────────────────────────────────────
        if poison_score >= VERDICT_POISONED:
            verdict = "POISONED"
        elif poison_score >= VERDICT_SUSPICIOUS:
            verdict = "SUSPICIOUS"
        elif poison_score >= VERDICT_WATCH:
            verdict = "WATCH"
        else:
            verdict = "CLEAN"

        # ── actions based on verdict ──────────────────────────────────
        rollback_triggered = False
        rollback_snapshot  = None

        if verdict in ("SUSPICIOUS", "POISONED"):
            self.health.freeze(
                reason=f"PoisonDetector verdict={verdict} (score={poison_score:.3f})"
            )
            actions.append("Primary model FROZEN - scoring continues, learning halted")
            findings.append(f"Poison score {poison_score:.3f} exceeds "
                            f"{'SUSPICIOUS' if verdict == 'SUSPICIOUS' else 'POISONED'} threshold")

        if verdict == "POISONED":
            # find the cleanest rollback point - the snapshot taken just
            # before the canary scores started declining
            clean_idx = self._find_clean_rollback_index(canary_ledger)
            success   = self.health.rollback(snapshot_index=clean_idx)
            if success:
                rollback_triggered = True
                rollback_snapshot  = self.health._snapshots[max(clean_idx, -len(self.health._snapshots))][1]
                actions.append(f"Primary model ROLLED BACK to pre-poisoning snapshot")
            else:
                actions.append("Rollback attempted but no valid snapshot found - manual intervention required")

        if verdict == "WATCH":
            actions.append("Increase daily canary check frequency")
            actions.append("Alert security team for manual inspection")

        if verdict == "CLEAN":
            # if previously frozen by us, safe to unfreeze
            if self.health.is_frozen:
                self.health.unfreeze()
                actions.append("Primary model UNFROZEN - audit passed")
            # take a fresh weekly snapshot as new rollback point
            self.health.take_snapshot("weekly")
            actions.append("Weekly snapshot taken as new clean checkpoint")

        # ── assemble result ───────────────────────────────────────────
        result = PoisonAuditResult(
            audit_date               = today,
            verdict                  = verdict,
            poison_score             = round(poison_score, 4),
            canary_trend_signal      = round(sig1, 4),
            suppression_signal       = round(sig2, 4),
            contamination_signal     = round(sig3, 4),
            sensitivity_delta_signal = round(sig4, 4),
            findings                 = findings,
            recommended_actions      = actions,
            canary_scores_week       = canary_week,
            canary_slope             = round(slope, 5),
            rollback_triggered       = rollback_triggered,
            rollback_snapshot        = rollback_snapshot,
        )

        self._append_audit_log(result)
        result.print_report()
        return result

    # ------------------------------------------------------------------
    # test 1 - canary score trend (linear regression over 7 days)
    # ------------------------------------------------------------------

    def _test_canary_trend(
        self,
        ledger:   list[dict],
        findings: list[str],
    ) -> tuple[float, float, list[float]]:
        """
        returns (signal, slope, weekly_canary_scores).
        signal is 0 for flat/rising, approaches 1 for steep decline.
        """
        if len(ledger) < 3:
            findings.append(f"Canary trend: only {len(ledger)} days of data - need 3+ for trend.")
            return 0.0, 0.0, []

        scores = [d["mean_canary_score"] for d in ledger]
        x      = np.arange(len(scores), dtype=float)

        slope, intercept, r, p, se = scipy_stats.linregress(x, scores)

        # negative slope = declining canary scores = bad
        # normalise: slope of -0.05/day over 7 days = score drop of 0.35
        # → we treat -0.05 as "near certain poison", clip at 0
        signal = float(np.clip(-slope / 0.05, 0.0, 1.0))

        latest_mean = scores[-1]
        first_mean  = scores[0]

        if slope < -0.02:
            findings.append(
                f"Canary trend: DECLINING - {first_mean:.3f} → {latest_mean:.3f} "
                f"over {len(scores)} days (slope={slope:+.4f}/day, p={p:.3f})"
            )
        elif slope < -0.005:
            findings.append(
                f"Canary trend: slight decline - slope={slope:+.4f}/day"
            )
        else:
            findings.append(
                f"Canary trend: STABLE - mean={latest_mean:.3f} (slope={slope:+.4f}/day)"
            )

        # per-canary breakdown: which specific attack types are being suppressed?
        if len(ledger) >= 2 and "canary_scores" in ledger[-1] and "canary_scores" in ledger[0]:
            latest_individual = np.array(ledger[-1]["canary_scores"])
            first_individual  = np.array(ledger[0]["canary_scores"])
            drops = first_individual - latest_individual
            suppressed_indices = np.where(drops > 0.15)[0]
            if len(suppressed_indices) > 0:
                from primary.model_health import CANARY_EVENTS
                for idx in suppressed_indices[:3]:  # show top 3
                    name = CANARY_EVENTS[idx].get("CommandLine", f"canary_{idx}")[:60]
                    findings.append(
                        f"  Suppressed canary #{idx}: score dropped "
                        f"{drops[idx]:.3f} → '{name}'"
                    )

        return signal, float(slope), scores

    # ------------------------------------------------------------------
    # test 2 - score distribution suppression (ks test on histograms)
    # ------------------------------------------------------------------

    def _test_score_suppression(
        self,
        ledger:   list[dict],
        findings: list[str],
    ) -> float:
        """
        compare this week's score histogram to the previous week's.
        returns ks statistic normalised to [0,1] as the signal.
        """
        if len(ledger) < 7:
            findings.append(f"Score suppression: only {len(ledger)} days - need 7+ for comparison.")
            return 0.0

        # split into two halves: previous week vs current week
        half = len(ledger) // 2
        prev_week = ledger[:half]
        this_week = ledger[half:]

        def _expand_histogram(days: list[dict]) -> np.ndarray:
            """reconstruct a pseudo-sample from 10-bin histograms."""
            all_samples = []
            for d in days:
                hist = d.get("hist", [])
                if not hist or len(hist) != 10:
                    continue
                bin_edges = np.linspace(0, 1, 11)
                bin_mids  = (bin_edges[:-1] + bin_edges[1:]) / 2
                for count, mid in zip(hist, bin_mids):
                    all_samples.extend([mid] * int(count))
            return np.array(all_samples) if all_samples else np.array([0.5])

        prev_sample = _expand_histogram(prev_week)
        this_sample = _expand_histogram(this_week)

        ks_stat, p_value = scipy_stats.ks_2samp(prev_sample, this_sample)

        # also compare median shift directly
        prev_p50 = np.median(prev_sample)
        this_p50 = np.median(this_sample)
        p50_drop = prev_p50 - this_p50  # positive = current week scores lower

        if ks_stat > 0.15 and p50_drop > 0.05:
            findings.append(
                f"Score suppression: distribution SHIFTED LEFT - "
                f"median {prev_p50:.3f} → {this_p50:.3f} (KS={ks_stat:.3f}, p={p_value:.3f})"
            )
        elif ks_stat > 0.08:
            findings.append(
                f"Score suppression: mild distribution shift (KS={ks_stat:.3f}, p={p_value:.3f})"
            )
        else:
            findings.append(
                f"Score suppression: STABLE distribution (KS={ks_stat:.3f})"
            )

        # signal: high ks + leftward shift = strong signal
        direction_boost = float(np.clip(p50_drop * 4, 0.0, 0.5))  # max +0.5 boost
        signal = float(np.clip(ks_stat + direction_boost, 0.0, 1.0))
        return signal

    # ------------------------------------------------------------------
    # test 3 - training buffer contamination
    # ------------------------------------------------------------------

    def _test_buffer_contamination(
        self,
        buffer:   np.ndarray,
        findings: list[str],
    ) -> float:
        """
        inspect the raw feature vectors in the primary's training buffer.
        flag rows whose feature combinations look like attack patterns.
        returns fraction of suspicious rows as signal.
        """
        if buffer.shape[0] < 10:
            findings.append(f"Buffer contamination: buffer too small ({buffer.shape[0]} rows).")
            return 0.0

        n = buffer.shape[0]

        # rule 1: suspicious token density (high) and encoded flag (set)
        if buffer.shape[1] > max(IDX_SUSP_TOKENS, IDX_ENCODED):
            rule1 = (buffer[:, IDX_SUSP_TOKENS] > 0.3) & (buffer[:, IDX_ENCODED] > 0.5)
        else:
            rule1 = np.zeros(n, dtype=bool)

        # rule 2: off-hours and privileged event - unusual combination in buffer
        if buffer.shape[1] > max(IDX_OFF_HOURS, IDX_IS_PRIV):
            rule2 = (buffer[:, IDX_OFF_HOURS] > 0.5) & (buffer[:, IDX_IS_PRIV] > 0.5)
        else:
            rule2 = np.zeros(n, dtype=bool)

        # rule 3: failed logon flag high - brute force in training data
        if buffer.shape[1] > IDX_IS_FAILED:
            rule3 = buffer[:, IDX_IS_FAILED] > 0.5
        else:
            rule3 = np.zeros(n, dtype=bool)

        suspicious_rows = (rule1 | rule2 | rule3)
        frac = float(suspicious_rows.sum() / n)

        # context: some suspicious events in training data is normal
        # (they're real events that happened to be benign).
        # we only flag if the fraction is implausibly high.
        if frac > 0.25:
            findings.append(
                f"Buffer contamination: {frac:.1%} of training buffer rows match "
                f"attack-pattern features (rule1={rule1.sum()}, rule2={rule2.sum()}, "
                f"rule3={rule3.sum()}) - this fraction is unusually high."
            )
        elif frac > 0.10:
            findings.append(
                f"Buffer contamination: {frac:.1%} suspicious rows in buffer (moderate).")
        else:
            findings.append(
                f"Buffer contamination: {frac:.1%} suspicious rows - NORMAL range.")

        # normalise: > 25% suspicious = signal 1.0; < 5% = 0.0
        signal = float(np.clip((frac - 0.05) / 0.20, 0.0, 1.0))
        return signal

    # ------------------------------------------------------------------
    # test 4 - sensitivity delta vs reference model
    # ------------------------------------------------------------------

    def _test_sensitivity_delta(self, findings: list[str]) -> float:
        """
        re-score the canary events with both the current scorer and the
        saved reference scorer.  a large drop means the current model
        has been desensitised.
        """
        from primary.model_health import CANARY_EVENTS

        if not self._load_reference():
            findings.append("Sensitivity delta: no usable reference snapshot.")
            return 0.0

        def canary_scores(scorer) -> list[float]:
            return [scorer.score_event(e, learn=False)["anomaly_score"] for e in CANARY_EVENTS]

        current_scores   = canary_scores(self.health.scorer)
        reference_scores = canary_scores(self._ref_scorer)

        cur_mean = float(np.mean(current_scores))
        ref_mean = float(np.mean(reference_scores))
        delta    = ref_mean - cur_mean   # positive = current is lower than reference

        if delta > 0.20:
            findings.append(
                f"Sensitivity delta: CRITICAL - current model scores canaries "
                f"{cur_mean:.3f} vs reference {ref_mean:.3f} (Δ={delta:+.3f}). "
                f"Model has become significantly less sensitive."
            )
        elif delta > 0.10:
            findings.append(
                f"Sensitivity delta: WARNING - current {cur_mean:.3f} vs "
                f"reference {ref_mean:.3f} (Δ={delta:+.3f})"
            )
        else:
            findings.append(
                f"Sensitivity delta: OK - current {cur_mean:.3f} vs "
                f"reference {ref_mean:.3f} (Δ={delta:+.3f})"
            )

        # normalise: delta of 0.25 → signal of 1.0
        signal = float(np.clip(delta / 0.25, 0.0, 1.0))
        return signal

    def _load_reference(self) -> bool:
        """false when there is no reference, or it was saved by an older version."""
        if self._ref_scorer is None and self.ref_snapshot_path.exists():
            from primary.realtime_scorer import RealtimeScorer
            try:
                self._ref_scorer = RealtimeScorer.load(str(self.ref_snapshot_path))
            except ValueError as e:
                print(f"  [PoisonDetector] reference snapshot unusable: {e}")
        return self._ref_scorer is not None

    # ------------------------------------------------------------------
    # rollback point selection
    # ------------------------------------------------------------------

    def _find_clean_rollback_index(self, canary_ledger: list[dict]) -> int:
        """
        find the index of the most recent snapshot that was taken before
        the canary scores started declining - i.e. the last known-clean point.

        strategy: walk backward through canary scores, find the first day
        where the score was still >= `HEALTHY_THRESHOLD`.  then map that day
        to the nearest snapshot.
        """
        from primary.model_health import CANARY_HEALTHY_THRESHOLD

        scores = [d["mean_canary_score"] for d in canary_ledger]
        # walk backward to find first healthy day
        clean_day = 0
        for i in range(len(scores) - 1, -1, -1):
            if scores[i] >= CANARY_HEALTHY_THRESHOLD:
                clean_day = i
                break

        # map to snapshot index - take the snapshot before the clean_day
        # we keep up to 4 snapshots; -1 is most recent, -2 one before, etc.
        # if poisoning started midweek, -2 is safer than -1
        if clean_day <= 2:
            return -2   # use the snapshot before last
        return -1   # most recent is probably still clean

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _append_audit_log(self, result: PoisonAuditResult) -> None:
        with open(self.audit_log_path, "a") as f:
            f.write(json.dumps(result.to_dict()) + "\n")

    def load_audit_history(self) -> list[dict]:
        if not self.audit_log_path.exists():
            return []
        results = []
        with open(self.audit_log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return results

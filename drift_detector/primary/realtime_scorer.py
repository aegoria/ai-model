"""
primary/realtime_scorer.py
--------------------------
real-time, per-event anomaly scorer - the core of the primary ai model.

design goals (from the project spec)
--------------------------------------
  • scores each event individually as it arrives (not in batches)
  • continuously adapts: model updates after every n events without full retraining
  • returns a score in [0, 1] within milliseconds per event
  • works immediately at startup with zero prior data (cold-start safe)

online learning approach
------------------------
we use a two-layer architecture:

  layer 1 - sliding-window isolation forest (swif)
      a standard isolation forest retrained on a rolling buffer of the last
      `BUFFER_SIZE` events. retraining happens every `UPDATE_INTERVAL` events.
      this gives stable, accurate scoring with predictable latency.

  layer 2 - sgd one-class svm (online fine-tuner)
      a stochastic gradient descent one-class svm that processes every single
      event with a partial_fit call. it adapts instantly to new patterns.
      uses nyström kernel approximation to handle non-linearity.

  final score = weighted combination of layer 1 + layer 2.

why two layers?
  - the if gives stable, high-quality scores once warm.
  - the sgd-ocsvm gives immediate adaptation when behavior shifts.
  - together they avoid both the cold-start brittleness of pure online
    methods and the staleness of pure batch methods.

cold-start behaviour
--------------------
  events 1-49    : only layer 2 (sgd-ocsvm) scores; if not yet fitted
  events 50+     : both layers active; weights shift toward if as buffer grows
  events 500+    : fully warm; if dominates (0.7) and sgd-ocsvm fine-tunes (0.3)

feature vector (29 dimensions)
--------------------------------
  extracted directly from a single event dict - no external feature pipeline
  needed, so this works on raw events in a streaming context:

  • event category flags     (6)  - is_logon, is_process, is_network, etc.
  • process features         (5)  - cmdline_len, entropy, suspicious_tokens, etc.
  • temporal features        (5)  - hour, dow, is_off_hours, is_weekend, etc.
  • auth features            (4)  - is_failed_logon, is_privileged, is_new_src, etc.
  • rate features            (9)  - rolling counts over 1min/5min/1h windows,
                                     computed from in-memory event ring buffer
"""

from __future__ import annotations

import re
import time
import pickle
import hashlib
import collections
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.ensemble        import IsolationForest
from sklearn.linear_model    import SGDOneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing   import StandardScaler


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

BUFFER_SIZE      = 2_000    # rolling event buffer for if retraining
UPDATE_INTERVAL  = 200      # retrain if every n events
MIN_EVENTS_FOR_IF = 50      # cold-start threshold
FEATURE_DIM      = 29

LAYER1_WEIGHT_WARM  = 0.70   # if weight when warm
LAYER2_WEIGHT_WARM  = 0.30   # sgd-ocsvm weight when warm
LAYER2_WEIGHT_COLD  = 1.00   # pure online when cold

# suspicious command-line pattern
_SUSP_RE  = re.compile(
    r"powershell|-enc|-nop|bypass|invoke-|iex\b|downloadstring|"
    r"webclient|certutil|bitsadmin|wmic|mshta|rundll32|regsvr32|"
    r"schtasks|sc\.exe|net\s+user|net\s+group|mimikatz|procdump|lsass",
    re.IGNORECASE,
)
_ENC_RE   = re.compile(r"-enc\b|/enc\b|base64", re.IGNORECASE)
_PRIV_IDS = {4672, 4673, 4648}
_FAIL_IDS = {4625, 4771}
_NET_IDS  = {5156, 5158, 3}   # windows filtering platform + sysmon net
_PROC_IDS = {4688, 4689, 1}   # process create/end + sysmon
_LOGON_IDS = {4624, 4625, 4648}


def _make_rate_deque():
    """top-level factory for defaultdict - required for pickle compatibility."""
    return collections.deque(maxlen=500)


# ---------------------------------------------------------------------------
# `RealtimeScorer`
# ---------------------------------------------------------------------------

class RealtimeScorer:
    """
    online, per-event anomaly scorer for the primary detection model.

    parameters
    ----------
    contamination   : expected fraction of anomalous events (for if)
    update_interval : retrain if every n events
    buffer_size     : max events in rolling training buffer
    nu              : sgd-ocsvm margin parameter (0-1; higher = more sensitive)
    random_state    : reproducibility seed
    """

    def __init__(
        self,
        contamination:   float = 0.02,
        update_interval: int   = UPDATE_INTERVAL,
        buffer_size:     int   = BUFFER_SIZE,
        nu:              float = 0.05,
        random_state:    int   = 42,
    ):
        self.contamination   = contamination
        self.update_interval = update_interval
        self.buffer_size     = buffer_size
        self._event_count    = 0
        self._since_retrain  = 0

        # freeze flag - set true by `ModelHealth` when poisoning is suspected.
        # scoring continues but no learning (buffer / sgd updates) occurs.
        self._frozen: bool = False

        # rolling buffer for if training
        self._buffer: collections.deque = collections.deque(maxlen=buffer_size)

        # layer 1 - isolation forest (retrained periodically)
        self._if_model:   IsolationForest | None = None
        self._if_scaler:  StandardScaler         = StandardScaler()
        self._if_fitted:  bool                   = False

        # layer 2 - sgd one-class svm (updated every event)
        self._nystroem  = Nystroem(
            kernel="rbf", gamma=0.1, n_components=50, random_state=random_state
        )
        self._sgd_svm   = SGDOneClassSVM(nu=nu, random_state=random_state)
        self._sgd_scaler = StandardScaler()
        self._sgd_fitted  = False
        self._sgd_warm    = False   # true after first partial_fit

        # rate counters: rolling windows by user/host
        # key → deque of timestamps (float seconds)
        self._rate_user:  dict[str, collections.deque] = collections.defaultdict(
            _make_rate_deque
        )
        self._rate_global: collections.deque = collections.deque(maxlen=10_000)

        # seen-entity tracking for novelty detection
        self._seen_users:    set = set()
        self._seen_hosts:    set = set()
        self._seen_procs:    set = set()
        self._seen_edges:    set = set()   # (user, host) tuples

        # performance stats
        self._score_times: collections.deque = collections.deque(maxlen=200)

    # ------------------------------------------------------------------
    # primary interface
    # ------------------------------------------------------------------

    def score_event(self, event: dict) -> dict:
        """
        score a single raw event dict (as received from parse_logs.py or
        the rust agent) and return a rich result dict.

        parameters
        ----------
        event : dict with fields like event_id, timestamp, `SubjectUserName`, etc.

        returns
        -------
        dict with keys:
            anomaly_score   float [0-1]
            severity        str   low / medium / high / critical
            is_anomaly      bool
            layer1_score    float (if score, or none if cold)
            layer2_score    float (sgd-ocsvm score)
            feature_vector  list[float]
            novelty_flags   list[str]   (human-readable novelty signals)
            processing_ms   float
        """
        t0  = time.perf_counter()
        now = self._parse_ts(event.get("timestamp", ""))

        # 1. extract features
        fv, novelty_flags = self._extract_features(event, now)

        # 2. update rate counters + seen sets
        self._update_state(event, fv, now)

        # 3. buffer event + retrain - skipped when frozen by secondary model
        self._event_count += 1
        if not self._frozen:
            self._buffer.append(fv)
            self._since_retrain += 1
            # 4. periodically retrain if
            if self._since_retrain >= self.update_interval and \
                    len(self._buffer) >= MIN_EVENTS_FOR_IF:
                self._retrain_if()
                self._since_retrain = 0

        # 5. layer 1 score
        l1_score = self._score_layer1(fv)

        # 6. layer 2 score (online update + score)
        l2_score = self._score_layer2(fv)

        # 7. fuse layers
        final_score = self._fuse(l1_score, l2_score)

        # 8. apply novelty boost (hard-coded patterns always escalate)
        final_score = self._apply_novelty_boost(final_score, novelty_flags)
        final_score = float(np.clip(final_score, 0.0, 1.0))

        severity, is_anomaly = self._classify(final_score)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._score_times.append(elapsed_ms)

        return {
            "anomaly_score":  round(final_score, 4),
            "severity":       severity,
            "is_anomaly":     is_anomaly,
            "layer1_score":   round(float(l1_score), 4) if l1_score is not None else None,
            "layer2_score":   round(float(l2_score), 4),
            "feature_vector": [round(x, 4) for x in fv.tolist()],
            "novelty_flags":  novelty_flags,
            "processing_ms":  round(elapsed_ms, 3),
            "event_count":    self._event_count,
        }

    def score_batch(self, events: list[dict]) -> list[dict]:
        """score a list of events sequentially, maintaining state between them."""
        return [self.score_event(e) for e in events]

    # ------------------------------------------------------------------
    # feature extraction
    # ------------------------------------------------------------------

    def _extract_features(
        self,
        event: dict,
        now:   datetime | None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        extract a 29-dimensional feature vector from a raw event dict.
        returns (feature_vector, novelty_flags).
        """
        eid      = int(event.get("event_id", 0) or 0)
        user     = str(event.get("SubjectUserName", event.get("user", "")) or "")
        host     = str(event.get("computer", "") or "")
        proc     = str(event.get("NewProcessName", "") or "")
        parent   = str(event.get("ParentProcessName", "") or "")
        cmdline  = str(event.get("CommandLine", "") or "")
        ts       = now or datetime.now(timezone.utc)

        novelty: list[str] = []

        # ── event category flags (6) ───────────────────────────────────
        f_is_logon   = float(eid in _LOGON_IDS)
        f_is_process = float(eid in _PROC_IDS)
        f_is_network = float(eid in _NET_IDS)
        f_is_priv    = float(eid in _PRIV_IDS)
        f_is_failed  = float(eid in _FAIL_IDS)
        f_is_system  = float(user.lower() in ("system", "local service",
                                               "network service", ""))

        # ── process features (5) ───────────────────────────────────────
        f_cmdlen   = min(len(cmdline) / 500.0, 1.0)
        f_entropy  = self._entropy(cmdline)
        f_susp_tok = min(len(_SUSP_RE.findall(cmdline)) / 5.0, 1.0)
        f_encoded  = float(bool(_ENC_RE.search(cmdline)))
        f_depth    = min(cmdline.count("\\") / 10.0, 1.0)

        par_base   = parent.lower().split("\\")[-1]
        _OFFICE    = {"winword.exe","excel.exe","powerpnt.exe","outlook.exe","onenote.exe"}
        f_office_spawn = float(par_base in _OFFICE and eid in _PROC_IDS)
        if f_office_spawn:
            novelty.append("office→process spawn")

        # ── temporal features (5) ──────────────────────────────────────
        hour          = ts.hour
        dow           = ts.weekday()
        f_hour_sin    = (np.sin(2 * np.pi * hour / 24) + 1) / 2
        f_hour_cos    = (np.cos(2 * np.pi * hour / 24) + 1) / 2
        f_off_hours   = float(hour < 7 or hour >= 19)
        f_weekend     = float(dow >= 5)
        f_dow_norm    = dow / 6.0

        # ── auth / access features (4) ────────────────────────────────
        f_new_user  = float(user not in self._seen_users and user != "")
        f_new_host  = float(host not in self._seen_hosts and host != "")
        f_new_proc  = float(proc not in self._seen_procs and proc != "")
        edge        = (user, host)
        f_new_edge  = float(edge not in self._seen_edges and user != "" and host != "")

        if f_new_user:  novelty.append(f"new user: {user}")
        if f_new_host:  novelty.append(f"new host: {host}")
        if f_new_edge:  novelty.append(f"new user→host edge: {user}→{host}")

        # ── rate features (9) - sliding windows ───────────────────────
        now_ts     = ts.timestamp()
        user_ts    = self._rate_user.get(user, collections.deque())
        global_ts  = self._rate_global

        def _count_window(dq, window_secs):
            cutoff = now_ts - window_secs
            return sum(1 for t in dq if t >= cutoff)

        f_user_1m   = min(_count_window(user_ts, 60)   / 20.0,  1.0)
        f_user_5m   = min(_count_window(user_ts, 300)  / 60.0,  1.0)
        f_user_1h   = min(_count_window(user_ts, 3600) / 200.0, 1.0)
        f_global_1m = min(_count_window(global_ts, 60)   / 100.0, 1.0)
        f_global_5m = min(_count_window(global_ts, 300)  / 300.0, 1.0)

        # inter-event gap for this user
        if user_ts:
            last = max(user_ts)
            gap  = min(now_ts - last, 3600) / 3600.0
        else:
            gap = 1.0
        f_user_gap = gap

        # failed login burst
        fail_key = f"__fail_{user}"
        fail_dq  = self._rate_user.get(fail_key, collections.deque())
        f_fail_rate = min(_count_window(fail_dq, 300) / 10.0, 1.0)
        if f_fail_rate >= 0.5:
            novelty.append(f"failed-logon burst ({int(f_fail_rate*10)}/5min)")

        f_event_id_norm = min(eid / 10000.0, 1.0)
        f_priv_rate     = float(eid in _PRIV_IDS) * f_user_1h

        fv = np.array([
            # category (6)
            f_is_logon, f_is_process, f_is_network,
            f_is_priv,  f_is_failed,  f_is_system,
            # process (6)
            f_cmdlen, f_entropy, f_susp_tok,
            f_encoded, f_depth, f_office_spawn,
            # temporal (5)
            f_hour_sin, f_hour_cos, f_off_hours, f_weekend, f_dow_norm,
            # auth/novelty (4)
            f_new_user, f_new_host, f_new_proc, f_new_edge,
            # rates (8)
            f_user_1m, f_user_5m, f_user_1h,
            f_global_1m, f_global_5m,
            f_user_gap, f_fail_rate, f_priv_rate,
        ], dtype=float)

        # suspicious token combination escalation
        if f_susp_tok > 0.2 and f_encoded:
            novelty.append("encoded+suspicious command line")
        if f_susp_tok > 0.4:
            novelty.append(f"high suspicious token density")

        return fv, novelty

    # ------------------------------------------------------------------
    # state updates
    # ------------------------------------------------------------------

    def _update_state(self, event: dict, fv: np.ndarray, now: datetime | None) -> None:
        ts  = (now or datetime.now(timezone.utc)).timestamp()
        eid = int(event.get("event_id", 0) or 0)
        user = str(event.get("SubjectUserName", event.get("user", "")) or "")
        host = str(event.get("computer", "") or "")
        proc = str(event.get("NewProcessName", "") or "")

        self._rate_global.append(ts)
        if user:
            self._rate_user[user].append(ts)
            self._seen_users.add(user)
        if host:
            self._seen_hosts.add(host)
        if proc:
            self._seen_procs.add(proc)
        if user and host:
            self._seen_edges.add((user, host))
        if eid in _FAIL_IDS and user:
            self._rate_user[f"__fail_{user}"].append(ts)

    # ------------------------------------------------------------------
    # layer 1 - isolation forest
    # ------------------------------------------------------------------

    def _retrain_if(self) -> None:
        X = np.array(list(self._buffer))
        try:
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            model = IsolationForest(
                n_estimators=100,
                contamination=self.contamination,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(Xs)
            self._if_model  = model
            self._if_scaler = scaler
            self._if_fitted  = True
        except Exception:
            pass  # keep old model on failure

    def _score_layer1(self, fv: np.ndarray) -> float | None:
        if not self._if_fitted:
            return None
        try:
            Xs  = self._if_scaler.transform(fv.reshape(1, -1))
            raw = -self._if_model.decision_function(Xs)[0]
            # normalise using buffer stats
            buf  = np.array(list(self._buffer))
            Xb   = self._if_scaler.transform(buf)
            raws = -self._if_model.decision_function(Xb)
            lo, hi = raws.min(), raws.max()
            if hi == lo:
                return 0.0
            return float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # layer 2 - sgd one-class svm (online)
    # ------------------------------------------------------------------

    def _score_layer2(self, fv: np.ndarray) -> float:
        try:
            if not self._sgd_warm:
                # cold: fit scaler and svm on first event
                self._sgd_scaler.partial_fit(fv.reshape(1, -1))
                Xs = self._sgd_scaler.transform(fv.reshape(1, -1))
                Xk = self._nystroem.fit_transform(Xs)
                self._sgd_svm.partial_fit(Xk)
                self._sgd_warm = True
                return 0.0

            if not self._frozen:
                self._sgd_scaler.partial_fit(fv.reshape(1, -1))
            Xs = self._sgd_scaler.transform(fv.reshape(1, -1))
            Xk = self._nystroem.transform(Xs)

            # score before update so we don't cheat
            raw = float(self._sgd_svm.score_samples(Xk)[0])

            # partial fit - online update (skipped when frozen)
            if not self._frozen:
                self._sgd_svm.partial_fit(Xk)

            # normalise: score_samples range varies; use sigmoid squashing
            score = float(1.0 / (1.0 + np.exp(raw)))   # high raw = normal = low anomaly
            return float(np.clip(score, 0.0, 1.0))
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # fusion + classification
    # ------------------------------------------------------------------

    def _fuse(self, l1: float | None, l2: float) -> float:
        n = self._event_count
        if l1 is None:
            return l2

        # weight shifts toward if as buffer fills
        warmup = min(n / 500.0, 1.0)
        w1 = LAYER2_WEIGHT_WARM + (LAYER1_WEIGHT_WARM - LAYER2_WEIGHT_WARM) * warmup
        # w1 here is actually layer1 weight
        w1 = LAYER2_WEIGHT_WARM + (LAYER1_WEIGHT_WARM - LAYER2_WEIGHT_WARM) * warmup
        w2 = 1.0 - w1
        return float(w1 * l1 + w2 * l2)

    def _apply_novelty_boost(self, score: float, flags: list[str]) -> float:
        """certain novelty signals add a deterministic floor to the score."""
        if not flags:
            return score
        high_risk = {"encoded+suspicious command line", "office→process spawn",
                     "high suspicious token density"}
        boost = 0.0
        for f in flags:
            if f in high_risk:
                boost = max(boost, 0.30)
            elif f.startswith("failed-logon burst"):
                boost = max(boost, 0.20)
            elif f.startswith("new user→host"):
                boost = max(boost, 0.10)
        return max(score, boost)

    def _classify(self, score: float) -> tuple[str, bool]:
        if score >= 0.85:
            return "CRITICAL", True
        if score >= 0.65:
            return "HIGH", True
        if score >= 0.40:
            return "MEDIUM", False
        return "LOW", False

    # ------------------------------------------------------------------
    # utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _entropy(s: str) -> float:
        if not s:
            return 0.0
        arr = np.frombuffer(s.encode("utf-8", errors="replace"), dtype=np.uint8)
        _, counts = np.unique(arr, return_counts=True)
        p = counts / counts.sum()
        entropy = -np.dot(p, np.log2(p + 1e-12))
        return float(min(entropy / 8.0, 1.0))   # normalise to [0,1]

    @staticmethod
    def _parse_ts(ts_str: str) -> datetime | None:
        if not ts_str:
            return None
        try:
            return pd.to_datetime(ts_str, utc=True).to_pydatetime()
        except Exception:
            return None

    def performance_stats(self) -> dict:
        times = list(self._score_times)
        if not times:
            return {}
        return {
            "events_scored":  self._event_count,
            "mean_ms":        round(float(np.mean(times)), 3),
            "p95_ms":         round(float(np.percentile(times, 95)), 3),
            "p99_ms":         round(float(np.percentile(times, 99)), 3),
            "buffer_size":    len(self._buffer),
            "if_fitted":      self._if_fitted,
            "seen_users":     len(self._seen_users),
            "seen_hosts":     len(self._seen_hosts),
            "seen_edges":     len(self._seen_edges),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "RealtimeScorer":
        with open(path, "rb") as f:
            return pickle.load(f)


# avoid circular import from _parse_ts
try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

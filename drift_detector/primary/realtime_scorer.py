"""
primary/realtime_scorer.py
--------------------------
scores one event at a time for how unusual it is, compared with what this system normally does.

three layers look at the same 29 features:

  isolation forest    retrained on a rolling buffer. finds odd combinations of ordinary values
  one class svm       updated with every event. follows slow changes between retrains
  deviation           how far the most unusual features are from their typical value. catches
                      values never seen before, which the other two cannot: a feature that was
                      always zero gives a forest nothing to split on

the raw outputs mean nothing on their own, so each layer is calibrated against the buffer: 0.5
means "as far out as a rare event", and normal traffic stays close to 0. nothing is judged until
`WARMUP_EVENTS` events have been seen.

learning is separate from scoring. `score_event(event, learn=False)` leaves the model exactly as it
was, which the health checks depend on: they score known attacks, and those must never be learned.
"""

from __future__ import annotations

import collections
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.preprocessing import StandardScaler

from storage import read_json, write_json

# bump when the features or the saved fields change, so an old file is refused instead of misread
STATE_VERSION = 3

BUFFER_SIZE = 2_000     # events kept for training
UPDATE_INTERVAL = 200   # retrain after this many new events
WARMUP_EVENTS = 50      # no judgement before this many
BLOCK_SIZE = 100        # events judged together, see score_many
LAYER_WEIGHTS = {"forest": 0.20, "svm": 0.20, "deviation": 0.60}

# name, smallest spread that counts as normal variation. the floor keeps a feature that barely ever
# moves from turning every small change into a huge deviation. clock features get a high one: an
# event an hour later than usual is not an attack
FEATURES: list[tuple[str, float]] = [
    ("login event", 0.5), ("process event", 0.5), ("network event", 0.5),
    ("privileged event", 0.4), ("failed login", 0.3), ("system account", 0.5),
    ("command length", 0.1), ("command randomness", 0.2), ("suspicious words", 0.02),
    ("encoded command", 0.1), ("path depth", 0.2), ("started by an office app", 0.1),
    ("time of day", 0.4), ("time of day", 0.4), ("outside office hours", 0.5), ("weekend", 0.5),
    ("day of week", 0.5),
    ("new user", 0.35), ("new host", 0.35), ("new program", 0.35), ("new user on this host", 0.35),
    ("user events per minute", 0.1), ("user events per 5 minutes", 0.1), ("user events per hour", 0.15),
    ("all events per minute", 0.15), ("all events per 5 minutes", 0.15),
    ("pause since the user's last event", 0.5), ("failed logins per 5 minutes", 0.1),
    ("privileged events per hour", 0.1),
]
FEATURE_DIM = len(FEATURES)
_FLOORS = np.array([floor for _, floor in FEATURES])
# someone new on a new host sets all of these at once. that is one surprise, not four
_NOVELTY = [i for i, (name, _) in enumerate(FEATURES) if name.startswith("new ")]

_SUSPICIOUS = re.compile(
    r"powershell|-enc\b|-nop\b|bypass|invoke-|\biex\b|downloadstring|webclient|certutil|bitsadmin|"
    r"wmic|mshta|rundll32|regsvr32|schtasks|sc\.exe|binpath|net\s+(?:user|group|localgroup)|mimikatz|"
    r"sekurlsa|procdump|lsass|"
    r"/dev/tcp/|/etc/shadow|base64\s+-d|\|\s*(?:ba)?sh\b|\bnc\b|ncat|nmap|masscan|hydra|hashcat|"
    # the search after an rm ends at the next one, or a line of nothing but "rm rm rm" would take minutes
    r"authorized_keys|useradd|adduser|usermod|chmod\s+\+s|history\s+-c|rm\s(?:(?!rm\s).)*?/var/log|crontab",
    re.IGNORECASE,
)
_ENCODED = re.compile(r"-enc\b|/enc\b|-encodedcommand|base64", re.IGNORECASE)
_PRIVILEGED = {4672, 4673, 4648}
_FAILED = {4625, 4771}
_NETWORK = {5156, 5158, 3}
_PROCESS = {4688, 4689, 1}
_LOGON = {4624, 4625, 4648}
_OFFICE = {"winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe", "onenote.exe"}


class _Calibration:
    """turns raw layer output into 0..1 using the typical value and spread over normal traffic."""

    def __init__(self, raw: np.ndarray):
        self.centre = float(np.median(raw))
        # distance to the 95th percentile. a plain standard deviation would be stretched by outliers
        self.spread = max(float(np.percentile(raw, 95)) - self.centre, 1e-3)

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        distance = np.clip((raw - self.centre) / self.spread, -50, 50)
        # 1 is the 95th percentile and stays low, 2.5 is far outside and lands on 0.5
        return 1.0 / (1.0 + np.exp(-2.0 * (distance - 2.5)))


class RealtimeScorer:
    """
    parameters
    ----------
    contamination   : expected share of anomalies in normal traffic
    update_interval : retrain after this many learned events
    buffer_size     : events kept for training
    nu              : one class svm margin, higher is more sensitive
    random_state    : seed, the same events always give the same scores
    """

    def __init__(
        self,
        contamination: float = 0.02,
        update_interval: int = UPDATE_INTERVAL,
        buffer_size: int = BUFFER_SIZE,
        nu: float = 0.05,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.update_interval = update_interval
        self.nu = nu
        self.random_state = random_state

        # set by `ModelHealth` when poisoning is suspected: events are scored but not learned
        self._frozen = False
        self._freeze_reason = ""

        self._buffer: collections.deque = collections.deque(maxlen=buffer_size)
        self._event_count = 0
        self._since_retrain = 0
        self._trained_on = np.empty((0, FEATURE_DIM))   # the buffer as it was at the last retrain

        self._scaler: StandardScaler | None = None
        self._forest: IsolationForest | None = None
        self._kernel: Nystroem | None = None
        self._svm: SGDOneClassSVM | None = None
        self._typical = np.zeros(FEATURE_DIM)
        self._spread = _FLOORS.copy()
        self._calibration: dict[str, _Calibration] = {}

        # rolling activity, as timestamps in seconds
        self._rate_user: dict[str, collections.deque] = {}
        self._rate_failed: dict[str, collections.deque] = {}
        self._rate_global: collections.deque = collections.deque(maxlen=1_000)

        self._seen_users: set = set()
        self._seen_hosts: set = set()
        self._seen_procs: set = set()
        self._seen_edges: set = set()   # (user, host)

        self._score_times: collections.deque = collections.deque(maxlen=200)

    @property
    def _if_fitted(self) -> bool:
        return self._forest is not None

    @property
    def ready(self) -> bool:
        return self._forest is not None

    # ------------------------------------------------------------------
    # scoring
    # ------------------------------------------------------------------

    def score_event(self, event: dict, learn: bool = True) -> dict:
        """
        score one event. with learn=False, or while frozen, the model itself does not change.
        a frozen model still keeps track of activity, so rates stay correct.

        returns anomaly_score (0 to 1), severity, is_anomaly, the three layer scores, reasons
        (what made the event unusual, strongest first) and novelty_flags.
        """
        return self.score_many([event], [learn])[0]

    def score_many(self, events: list[dict], learn: list[bool] | None = None) -> list[dict]:
        """
        score events in order. same as calling `score_event` for each, only much faster, because
        the models judge a block of events in one call and learn from it afterwards.
        """
        learn = learn if learn is not None else [True] * len(events)
        results = []
        for start in range(0, len(events), BLOCK_SIZE):
            block = slice(start, start + BLOCK_SIZE)
            results.extend(self._score_block(events[block], learn[block]))
        return results

    def _score_block(self, events: list[dict], learn: list[bool]) -> list[dict]:
        started = time.perf_counter()
        rows, flags = [], []
        for event, remember in zip(events, learn):
            # one at a time: the rates of an event depend on the ones before it
            now = self._parse_ts(event.get("timestamp")) or datetime.now(timezone.utc)
            features, novelty = self._extract_features(event, now)
            rows.append(features)
            flags.append(novelty)
            if remember:
                self._update_activity(event, now)
                self._event_count += 1
        matrix = np.array(rows)

        layers = self._score_layers(matrix) if self.ready else None
        total = sum(LAYER_WEIGHTS[name] * values for name, values in layers.items()) if layers else np.zeros(len(rows))
        results = []
        for i, features in enumerate(rows):
            score = float(np.clip(total[i], 0.0, 1.0))
            severity, is_anomaly = self._classify(score)
            results.append({
                "anomaly_score": round(score, 4),
                "severity": severity,
                "is_anomaly": is_anomaly,
                "warming_up": layers is None,
                "layer_scores": {k: round(float(v[i]), 4) for k, v in layers.items()} if layers else {},
                "reasons": self.explain(features) if layers else [],
                "novelty_flags": flags[i],
            })

        if not self._frozen and any(learn):
            self._learn(matrix[np.array(learn, dtype=bool)])
        self._score_times.append((time.perf_counter() - started) * 1000 / len(rows))
        return results

    def score_batch(self, events: list[dict]) -> list[dict]:
        return self.score_many(events)

    def _deviations(self, features: np.ndarray) -> np.ndarray:
        # capped, so one extreme feature cannot outweigh everything else
        return np.minimum(np.abs(features - self._typical) / self._spread, 10.0)

    @staticmethod
    def _top_deviation(deviations: np.ndarray) -> np.ndarray:
        # mean of the three largest: a single odd feature is common, several at once are not
        deviations = deviations.copy()
        newest = deviations[:, _NOVELTY].max(axis=1)
        deviations[:, _NOVELTY] = 0.0
        deviations[:, _NOVELTY[0]] = newest
        return np.sort(deviations, axis=1)[:, -3:].mean(axis=1)

    def _score_layers(self, matrix: np.ndarray) -> dict[str, np.ndarray]:
        scaled = self._scaler.transform(matrix)
        raw = {
            "forest": -self._forest.score_samples(scaled),
            "svm": -self._svm.decision_function(self._kernel.transform(scaled)),
            "deviation": self._top_deviation(self._deviations(matrix)),
        }
        return {name: self._calibration[name](values) for name, values in raw.items()}

    def explain(self, features: np.ndarray, limit: int = 3) -> list[dict]:
        """the features furthest from normal, in words."""
        reasons: dict[str, dict] = {}
        deviations = self._deviations(features)
        for i in np.argsort(deviations)[::-1]:
            if deviations[i] < 2.0 or len(reasons) == limit:
                break
            name = FEATURES[i][0]
            reasons.setdefault(name, {
                "feature": name,
                "direction": "higher" if features[i] > self._typical[i] else "lower",
                "deviation": round(float(deviations[i]), 1),
            })
        return list(reasons.values())

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------

    def _learn(self, matrix: np.ndarray) -> None:
        self._buffer.extend(matrix)
        self._since_retrain += len(matrix)
        if self.ready:
            self._svm.partial_fit(self._kernel.transform(self._scaler.transform(matrix)))
        due = not self.ready or self._since_retrain >= self.update_interval
        if due and len(self._buffer) >= WARMUP_EVENTS:
            self._train(np.array(self._buffer))

    def _train(self, data: np.ndarray) -> None:
        """the same rows always give the same models, which is what lets a restart rebuild them."""
        scaler = StandardScaler().fit(data)
        scaled = scaler.transform(data)
        forest = IsolationForest(
            n_estimators=100, contamination=self.contamination, random_state=self.random_state
        ).fit(scaled)
        kernel = Nystroem(
            kernel="rbf", gamma=1.0 / FEATURE_DIM, n_components=min(50, len(data)), random_state=self.random_state
        ).fit(scaled)
        mapped = kernel.transform(scaled)
        svm = SGDOneClassSVM(nu=self.nu, random_state=self.random_state).fit(mapped)

        self._trained_on = data
        self._scaler, self._forest, self._kernel, self._svm = scaler, forest, kernel, svm
        self._typical = np.median(data, axis=0)
        self._spread = np.maximum(data.std(axis=0), _FLOORS)
        deviations = self._deviations(data)
        self._calibration = {
            "forest": _Calibration(-forest.score_samples(scaled)),
            "svm": _Calibration(-svm.decision_function(mapped)),
            "deviation": _Calibration(self._top_deviation(deviations)),
        }
        self._since_retrain = 0

    def _update_activity(self, event: dict, now: datetime) -> None:
        ts = now.timestamp()
        user, host, proc = self._who(event)
        self._rate_global.append(ts)
        if user:
            if user not in self._rate_user and len(self._rate_user) >= 10_000:
                self._rate_user.pop(next(iter(self._rate_user)))  # made up names must not fill the memory
            self._rate_user.setdefault(user, collections.deque(maxlen=500)).append(ts)
            self._seen_users.add(user)
            if _event_id(event) in _FAILED:
                self._rate_failed.setdefault(user, collections.deque(maxlen=100)).append(ts)
        if host:
            self._seen_hosts.add(host)
        if proc:
            self._seen_procs.add(proc)
        if user and host:
            self._seen_edges.add((user, host))

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------

    @staticmethod
    def _who(event: dict) -> tuple[str, str, str]:
        user = str(event.get("SubjectUserName") or event.get("user") or "")
        return user, str(event.get("computer") or ""), str(event.get("NewProcessName") or "")

    def _extract_features(self, event: dict, now: datetime) -> tuple[np.ndarray, list[str]]:
        event_id = _event_id(event)
        user, host, proc = self._who(event)
        command = str(event.get("CommandLine") or "")
        parent = str(event.get("ParentProcessName") or "").lower().replace("/", "\\").split("\\")[-1]

        suspicious = min(len(_SUSPICIOUS.findall(command)) / 5.0, 1.0)
        encoded = bool(_ENCODED.search(command))
        office = parent in _OFFICE and event_id in _PROCESS
        new_user = bool(user) and user not in self._seen_users
        new_host = bool(host) and host not in self._seen_hosts
        new_proc = bool(proc) and proc not in self._seen_procs
        new_edge = bool(user and host) and (user, host) not in self._seen_edges

        at = now.timestamp()
        mine = self._rate_user.get(user, ())
        earlier = [t for t in mine if t <= at]
        pause = min(at - max(earlier), 3600) / 3600 if earlier else 1.0
        per_hour = min(_within(mine, at, 3600) / 200, 1.0)
        failures = _within(self._rate_failed.get(user, ()), at, 300) + (event_id in _FAILED)
        failed_rate = min(failures / 10, 1.0)
        angle = 2 * np.pi * now.hour / 24

        features = np.array([
            event_id in _LOGON, event_id in _PROCESS, event_id in _NETWORK,
            event_id in _PRIVILEGED, event_id in _FAILED,
            user.lower() in ("system", "local service", "network service", ""),
            min(len(command) / 500, 1.0), self._entropy(command), suspicious, encoded,
            min((command.count("\\") + command.count("/")) / 10, 1.0), office,
            (np.sin(angle) + 1) / 2, (np.cos(angle) + 1) / 2,
            now.hour < 7 or now.hour >= 19, now.weekday() >= 5, now.weekday() / 6,
            new_user, new_host, new_proc, new_edge,
            min(_within(mine, at, 60) / 20, 1.0), min(_within(mine, at, 300) / 60, 1.0), per_hour,
            min(_within(self._rate_global, at, 60) / 100, 1.0),
            min(_within(self._rate_global, at, 300) / 300, 1.0),
            pause, failed_rate, per_hour if event_id in _PRIVILEGED else 0.0,
        ], dtype=float)

        flags = [
            text for hit, text in [
                (office, "office app started a program"),
                (new_user, f"new user: {user}"),
                (new_host, f"new host: {host}"),
                (new_edge and not new_user and not new_host, f"first time {user} is seen on {host}"),
                (failures >= 5, f"{failures} failed logins for {user} in 5 minutes"),
                (encoded and suspicious > 0.2, "encoded and suspicious command"),
                (suspicious > 0.4, "several suspicious words in one command"),
            ] if hit
        ]
        return features, flags

    @staticmethod
    def _classify(score: float) -> tuple[str, bool]:
        if score >= 0.85:
            return "CRITICAL", True
        if score >= 0.65:
            return "HIGH", True
        if score >= 0.40:
            return "MEDIUM", False
        return "LOW", False

    @staticmethod
    def _entropy(text: str) -> float:
        if not text:
            return 0.0
        _, counts = np.unique(np.frombuffer(text.encode("utf-8", "replace"), dtype=np.uint8), return_counts=True)
        p = counts / counts.sum()
        return float(min(-np.dot(p, np.log2(p)) / 8.0, 1.0))

    @staticmethod
    def _parse_ts(value) -> datetime | None:
        if not value:
            return None
        try:
            parsed = pd.to_datetime(value, utc=True)
            return None if pd.isna(parsed) else parsed.to_pydatetime()
        except (ValueError, TypeError, OverflowError):
            return None

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------

    def performance_stats(self) -> dict:
        times = list(self._score_times)
        if not times:
            return {}
        return {
            "events_scored": self._event_count,
            "mean_ms": round(float(np.mean(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "buffer_size": len(self._buffer),
            "if_fitted": self._if_fitted,
            "seen_users": len(self._seen_users),
            "seen_hosts": len(self._seen_hosts),
        }

    def state(self) -> dict:
        """
        everything a restart needs, as plain numbers and names. the models themselves are not in it:
        they are trained again on the rows they were trained on. only the svm moved on after that.
        """
        since = min(self._since_retrain, len(self._buffer))
        rows = [*self._trained_on, *list(self._buffer)[len(self._buffer) - since:]]
        return {
            "version": STATE_VERSION,
            "settings": {
                "contamination": self.contamination, "update_interval": self.update_interval,
                "buffer_size": self._buffer.maxlen, "nu": self.nu, "random_state": self.random_state,
            },
            "frozen": self._freeze_reason if self._frozen else None,
            "events": self._event_count,
            "trained_on": len(self._trained_on),
            "rows": [row.tolist() for row in rows],
            "svm": {"coef": self._svm.coef_.tolist(), "offset": self._svm.offset_.tolist(), "t": float(self._svm.t_)}
            if self.ready else None,
            "activity": {
                "user": {name: list(times) for name, times in self._rate_user.items()},
                "failed": {name: list(times) for name, times in self._rate_failed.items()},
                "all": list(self._rate_global),
            },
            "seen": {
                "users": sorted(self._seen_users), "hosts": sorted(self._seen_hosts),
                "programs": sorted(self._seen_procs), "pairs": sorted(self._seen_edges),
            },
        }

    @classmethod
    def from_state(cls, state: dict) -> "RealtimeScorer":
        if state["version"] != STATE_VERSION:
            raise ValueError(f"it is a version {state['version']} file, this program writes version {STATE_VERSION}")
        scorer = cls(**state["settings"])
        rows, trained_on = np.array(state["rows"], dtype=float).reshape(-1, FEATURE_DIM), state["trained_on"]
        if not np.isfinite(rows).all() or not 0 <= trained_on <= len(rows):
            raise ValueError("its rows are not what a model was trained on")
        if trained_on:
            scorer._train(rows[:trained_on])
            coef, offset = np.array(state["svm"]["coef"], dtype=float), np.array(state["svm"]["offset"], dtype=float)
            if coef.shape != scorer._svm.coef_.shape or offset.shape != (1,):
                raise ValueError("the svm does not fit the rows it was trained on")
            scorer._svm.coef_, scorer._svm.offset_, scorer._svm.t_ = coef, offset, state["svm"]["t"]
        scorer._buffer.extend(rows)
        scorer._since_retrain = len(rows) - trained_on
        scorer._event_count = state["events"]
        scorer._frozen, scorer._freeze_reason = state["frozen"] is not None, state["frozen"] or ""

        activity, seen = state["activity"], state["seen"]
        scorer._rate_user = {name: collections.deque(times, maxlen=500) for name, times in activity["user"].items()}
        scorer._rate_failed = {name: collections.deque(times, maxlen=100) for name, times in activity["failed"].items()}
        scorer._rate_global.extend(activity["all"])
        scorer._seen_users, scorer._seen_hosts = set(seen["users"]), set(seen["hosts"])
        scorer._seen_procs, scorer._seen_edges = set(seen["programs"]), {(user, host) for user, host in seen["pairs"]}
        return scorer

    def save(self, path: str) -> None:
        write_json(path, self.state())

    @classmethod
    def load(cls, path: str) -> "RealtimeScorer":
        """a ValueError says why a file cannot be used."""
        state = read_json(path)
        if state is None:
            raise ValueError(f"there is no {path}")
        try:
            return cls.from_state(state)
        except (KeyError, TypeError, AttributeError) as problem:
            raise ValueError(f"something is missing in it or has the wrong shape: {problem!r}") from problem


def _event_id(event: dict) -> int:
    try:
        return int(event.get("event_id") or 0)
    except (ValueError, TypeError):
        return 0


def _within(times, now: float, seconds: float) -> int:
    """how many fall in the window ending now. replayed logs may hold later ones, those are not counted."""
    return sum(1 for t in times if now - seconds <= t <= now)

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "drift_detector")]

from primary.realtime_scorer import RealtimeScorer  # noqa: E402
from unified_engine import UnifiedEngine  # noqa: E402


def normal_events(count: int, seed: int = 1) -> list[dict]:
    """three people doing ordinary work on three machines during the day."""
    rng = random.Random(seed)
    at = datetime(2026, 11, 2, 8, tzinfo=timezone.utc)
    events = []
    for _ in range(count):
        at += timedelta(seconds=rng.randint(5, 120))
        kind = rng.random()
        event = {
            "timestamp": at.isoformat(),
            "SubjectUserName": rng.choice(["deploy", "alice", "bob"]),
            "computer": rng.choice(["web", "db", "ws1"]),
            "NewProcessName": "sshd",
            "CommandLine": "",
            "event_id": 4624,
        }
        if kind > 0.97:
            event["event_id"] = 4625
        elif kind > 0.8:
            event.update(event_id=4672, NewProcessName="sudo",
                         CommandLine=rng.choice(["/usr/bin/apt update", "/bin/systemctl restart nginx"]))
        elif kind > 0.6:
            event.update(event_id=4688, NewProcessName="cron", CommandLine="/usr/lib/php/sessionclean")
        events.append(event)
    return events


@pytest.fixture(scope="session")
def _trained() -> bytes:
    import pickle
    scorer = RealtimeScorer()
    scorer.score_many(normal_events(1200))
    return pickle.dumps(scorer)


@pytest.fixture
def scorer(_trained) -> RealtimeScorer:
    import pickle
    return pickle.loads(_trained)


@pytest.fixture
def engine(tmp_path) -> UnifiedEngine:
    return UnifiedEngine(str(tmp_path / "health"), str(tmp_path / "alerts.jsonl"), str(tmp_path / "out"))


@pytest.fixture(scope="session")
def demo_report() -> dict:
    """what `aegoria-rust demo` prints, trimmed. regenerate with tests/make_fixture.py"""
    return json.loads((Path(__file__).parent / "fixtures" / "demo_report.json").read_text(encoding="utf-8"))

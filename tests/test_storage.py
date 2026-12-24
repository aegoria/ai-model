"""what the service keeps on disk, and what happens to what earlier versions left there."""

import json
import pickle

from conftest import normal_events

from primary.model_health import ModelHealth
from primary.realtime_scorer import RealtimeScorer
from unified_engine import UnifiedEngine


class Planted:
    """what someone who can write to the state folder would leave there."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return open, (self.target, "w")


def test_pickles_of_an_earlier_version_are_never_opened(tmp_path, capsys):
    health = tmp_path / "health"
    health.mkdir()
    names = ["live_scorer.pkl", "reference_snapshot.pkl", "snapshot_weekly_20261201_030000.pkl"]
    for name in names:
        (health / name).write_bytes(pickle.dumps(Planted(str(tmp_path / "code_ran"))))
    engine = UnifiedEngine(str(health), str(tmp_path / "alerts.jsonl"), str(tmp_path / "out"))
    engine.scorer.score_many(normal_events(1200))
    engine.run_weekly()
    engine.health.rollback()

    assert not (tmp_path / "code_ran").exists()
    assert all((health / name).exists() for name in names)      # whose they are is not ours to decide
    said = capsys.readouterr().out
    assert "live_scorer.pkl" in said and "learns again" in said


def test_an_old_history_does_not_count_against_a_new_model(tmp_path):
    # days of a model that knew this system well, left by the version before
    good = [{"date": f"2026-12-0{d}", "mean_canary_score": 0.9, "canary_scores": [0.9] * 15} for d in range(1, 8)]
    (tmp_path / "canary_ledger.json").write_text(json.dumps(good))
    health = ModelHealth(RealtimeScorer(), tmp_path)
    health.scorer.score_many(normal_events(1200))
    health.save()
    assert health.status()["canary_days"] == 1


def test_other_files_next_to_the_snapshots_do_no_harm(tmp_path):
    (tmp_path / "snapshot_weekly_20261201_030000.json").write_text("{}")
    health = ModelHealth(RealtimeScorer(), tmp_path)
    health.scorer.score_many(normal_events(1200))
    health.save()
    assert health.status()["snapshots"] == 1 and health.rollback().startswith("snapshot_2")


def test_a_file_that_cannot_be_used_is_kept_aside(tmp_path, capsys):
    newer = '{"model": {"version": 99}}'
    (tmp_path / "live_model.json").write_text(newer)
    ModelHealth(RealtimeScorer(), tmp_path).save()
    assert (tmp_path / "live_model.unusable").read_text() == newer
    assert "version 99" in capsys.readouterr().out

"""The learning loop, end to end (GAPS 8.3 drift -> retrain, 8.4 cold-start ladder, C7).

`algo/mlops.py` implemented drift detection, the shadow -> candidate -> champion
ladder and rollback, and nothing in the product called any of it: `RankerTrainer.train`
had no caller outside tests, and no code recorded the features a model would learn
from. "Automatic retrain" was a manual command that did not exist.
"""

from __future__ import annotations

import asyncio
import pathlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import mlops
from alphadesk.algo.mlops import MIN_EVAL_SAMPLES, MLOpsLoop, Stage, detect_drift
from alphadesk.algo.training import FEATURES, MIN_TRAINING_SAMPLES
from alphadesk.data.store import MemoryStore
from alphadesk.services import cycle, mlops_job
from alphadesk.services.scoring import OutcomeScorer

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------- C7: training rows exist


def test_a_published_pick_carries_the_features_it_was_ranked_on():
    """Nothing ever wrote a `features` dict, so the trainer had no real input."""
    result = _run(cycle.run_cycle(get_adapter("mock", 60)))

    assert result.picks
    for pick in result.picks:
        assert pick.features, pick.symbol
        assert set(pick.features) <= set(FEATURES)
        assert pick.features["rsi14"] is not None
        # not measured at this call site: None, never a fabricated 0.0
        assert pick.features["vix"] is None


def test_a_scored_outcome_carries_the_features_and_decision_time_it_was_made_with():
    adapter = get_adapter("mock", 30)
    history = adapter.history("TCS", 500)
    decided = history.index[-60].to_pydatetime()
    store = MemoryStore()
    close = float(history["close"].iloc[-60])
    store.recommendations.append({
        "id": "r1", "symbol": "TCS", "created_at": decided, "entry_high": close,
        "stop_loss": close * 0.95, "target1": close * 1.05, "suggested_qty": 1,
        "regime": "neutral", "agent_breakdown": {}, "features": {"rsi14": 55.0, "vix": None},
    })

    scored = _run(OutcomeScorer(store, adapter).score_due(now=history.index[-1].to_pydatetime()
                                                         + timedelta(days=5)))
    assert scored
    row = next(iter(store.outcomes.values()))
    assert row["features"] == {"rsi14": 55.0, "vix": None}
    assert row["decided_at"] == decided


# --------------------------------------------------------- the job (C1 / C2)


def _rows(n, start, hit_when, symbols=1):
    """Labelled rows decided after `start`; `hit_when(score)` decides the label."""
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        score = float(rng.normal())
        out.append({
            "symbol": f"S{i % symbols}", "horizon_bucket": "1w", "hit_target": hit_when(score),
            "decided_at": start + timedelta(days=i), "checked_at": start + timedelta(days=i + 7),
            "features": {f: score for f in FEATURES}, "_score": score,
        })
    return out


def _store(rows):
    store = MemoryStore()
    for i, r in enumerate(rows):
        store.outcomes[(str(i), "1w")] = r
    return store


def _stage(tmp_path, stage, trained_at):
    loop = MLOpsLoop(tmp_path)
    loop.state.stage, loop.state.trained_at = stage, trained_at
    loop.state.baseline_auc = 0.70
    loop._save_state()


def _predict(sign):
    return lambda rows: [1 / (1 + np.exp(-sign * r["_score"])) for r in rows]


def test_the_trained_at_time_survives_a_restart(tmp_path):
    """`_load_state` never read it back, so every process believed the model had
    never been trained and the monthly-refresh rule could not fire."""
    _stage(tmp_path, Stage.CHAMPION, NOW)
    assert MLOpsLoop(tmp_path).state.trained_at == NOW


def test_a_cold_desk_says_it_cannot_train_and_changes_nothing(tmp_path):
    out = _run(mlops_job.run_ml_pass(MemoryStore(), tmp_path, now=NOW))

    assert out["rows"] == 0
    assert out["retrain"]["decision"] is False
    assert out["stage_after"] == "factor_only"


def test_too_few_samples_is_not_reported_as_drift():
    """The refusal was itself flagged as drift, which then triggered a retrain
    on the very thing that says there is not enough data to judge."""
    report = detect_drift([0.6, 0.4, 0.7], [True, False, True])
    assert report.drifted is False and report.severity == "none"
    assert report.reasons, "the refusal must still be stated"


def test_a_model_that_stopped_working_out_of_sample_is_rolled_back(tmp_path):
    """Severe drift on post-training data demotes the model one rung, without a deploy."""
    trained = NOW - timedelta(days=200)
    _stage(tmp_path, Stage.CHAMPION, trained)
    rows = _rows(400, trained + timedelta(days=1), hit_when=lambda s: s > 0)

    out = _run(mlops_job.run_ml_pass(_store(rows), tmp_path, predict=_predict(-1), now=NOW))

    assert out["drift"]["severity"] == "severe"
    assert out["rolled_back"]["to"] == "candidate"
    assert MLOpsLoop(tmp_path).state.stage is Stage.CANDIDATE


def test_a_healthy_model_is_left_alone(tmp_path):
    """The null: a model that still discriminates must not be rolled back or retrained."""
    trained = NOW - timedelta(days=5)
    _stage(tmp_path, Stage.CHAMPION, trained)
    rows = _rows(400, trained + timedelta(days=1), hit_when=lambda s: s > 0)

    out = _run(mlops_job.run_ml_pass(_store(rows), tmp_path, predict=_predict(+1), now=NOW))

    assert out["rolled_back"] is None
    assert out["retrain"]["decision"] is False
    assert MLOpsLoop(tmp_path).state.stage is Stage.CHAMPION


def test_only_rows_decided_after_training_count_as_evidence(tmp_path):
    """Scoring a model on the rows it was fitted to measures memory, not skill."""
    trained = NOW - timedelta(days=100)
    _stage(tmp_path, Stage.CHAMPION, trained)
    before = _rows(300, trained - timedelta(days=400), hit_when=lambda s: s > 0)
    after = _rows(MIN_EVAL_SAMPLES - 1, trained + timedelta(days=1), hit_when=lambda s: s > 0)

    out = _run(mlops_job.run_ml_pass(_store(before + after), tmp_path, predict=_predict(-1), now=NOW))

    assert out["out_of_sample"] == MIN_EVAL_SAMPLES - 1
    assert out["rolled_back"] is None, "below the evaluation minimum there is no verdict"


def test_the_cold_start_retrains_once_enough_outcomes_exist(tmp_path, monkeypatch):
    """Leaving factor-only needs no human: enough labelled outcomes is the trigger."""
    calls = []
    monkeypatch.setattr(mlops.MLOpsLoop, "run",
                        lambda self, rows, horizon_days=21: calls.append(len(rows)) or {"trained": True})
    rows = _rows(MIN_TRAINING_SAMPLES, NOW - timedelta(days=900), hit_when=lambda s: s > 0)

    out = _run(mlops_job.run_ml_pass(_store(rows), tmp_path, predict=None, now=NOW))

    assert out["retrain"]["decision"] is True and calls == [MIN_TRAINING_SAMPLES]


def test_below_the_training_minimum_it_holds_at_factor_only(tmp_path, monkeypatch):
    monkeypatch.setattr(mlops.MLOpsLoop, "run", lambda *a, **k: pytest.fail("must not train"))
    rows = _rows(MIN_TRAINING_SAMPLES - 1, NOW - timedelta(days=900), hit_when=lambda s: s > 0)

    out = _run(mlops_job.run_ml_pass(_store(rows), tmp_path, now=NOW))

    assert out["retrain"]["decision"] is False


def test_the_nightly_job_runs_the_learning_pass():
    """The wiring: an unwired job is the failure this whole file exists for."""
    import alphadesk.cli_extra as cli_extra

    assert "run_ml_pass" in pathlib.Path(cli_extra.__file__).read_text(encoding="utf-8")

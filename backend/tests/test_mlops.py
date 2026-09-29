"""MLOps loop tests (GAPS §8.3, §8.4, M-2 … M-9).

The failure this whole module guards against is a model that quietly stops
working while continuing to publish confident numbers.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from alphadesk.algo.mlops import (
    SHADOW_MIN_SAMPLES, MLOpsLoop, Stage, audit_dataset,
    auc_beats_chance, auc_null_standard_error, class_weights, dataset_version,
    deduplicate_overlapping, detect_drift, impute, population_stability_index,
)
from alphadesk.algo.training import MIN_TRAINING_SAMPLES


def _rows(n: int, signal: float = 1.3, seed: int = 4, symbols: int = 40) -> list[dict]:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        x = rng.normal()
        hit = (signal * x + rng.normal()) > 0
        rows.append({
            "symbol": f"SYM{i % symbols}",
            "created_at": start + timedelta(days=i // symbols * 30 + i % 3),
            "hit_target": bool(hit),
            "features": {"rsi14": 50 + 10 * x, "adx14": 20 + rng.normal(),
                         "macd_hist": rng.normal()},
        })
    return rows


# ======================================================= M-2 overlapping labels


def test_overlapping_calls_on_one_symbol_are_collapsed():
    """Two calls three days apart with a one-month horizon are not two
    independent observations - counting both narrows every confidence interval."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        {"symbol": "TCS", "created_at": start, "hit_target": True},
        {"symbol": "TCS", "created_at": start + timedelta(days=3), "hit_target": True},
        {"symbol": "TCS", "created_at": start + timedelta(days=40), "hit_target": False},
    ]
    kept, dropped = deduplicate_overlapping(rows, horizon_days=21)
    assert dropped == 1
    assert len(kept) == 2


def test_different_symbols_never_overlap_each_other():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        {"symbol": "TCS", "created_at": start, "hit_target": True},
        {"symbol": "INFY", "created_at": start, "hit_target": True},
    ]
    kept, dropped = deduplicate_overlapping(rows, horizon_days=21)
    assert dropped == 0 and len(kept) == 2


def test_deduplication_keeps_the_earliest_of_a_cluster():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        {"symbol": "TCS", "created_at": start + timedelta(days=5), "hit_target": False},
        {"symbol": "TCS", "created_at": start, "hit_target": True},
    ]
    kept, _ = deduplicate_overlapping(rows, horizon_days=21)
    assert len(kept) == 1 and kept[0]["hit_target"] is True


def test_rows_without_a_timestamp_are_ignored():
    kept, _ = deduplicate_overlapping([{"symbol": "TCS", "hit_target": True}])
    assert kept == []


# ======================================================= M-3 / M-4 / M-9 hygiene


def test_a_clean_dataset_passes_the_gate():
    report = audit_dataset(_rows(MIN_TRAINING_SAMPLES + 200))
    assert report.usable and not report.problems
    assert report.version.startswith("ds-")


def test_too_few_rows_is_refused():
    report = audit_dataset(_rows(100))
    assert not report.usable
    assert any("need" in p for p in report.problems)


def test_a_mostly_missing_feature_is_refused():
    rows = _rows(MIN_TRAINING_SAMPLES + 100)
    for row in rows[:900]:
        row["features"]["adx14"] = None
    report = audit_dataset(rows)
    assert not report.usable
    assert any("adx14" in p and "missing" in p for p in report.problems)


def test_extreme_class_imbalance_is_refused():
    rows = _rows(MIN_TRAINING_SAMPLES + 100)
    for row in rows[:-10]:
        row["hit_target"] = False
    report = audit_dataset(rows)
    assert not report.usable
    assert any("imbalance" in p for p in report.problems)


def test_imputation_fills_with_a_stated_policy():
    """M-4: defaulting a missing feature to zero teaches 'unknown means average'."""
    rows = _rows(200)
    rows[0]["features"]["rsi14"] = None
    filled, fills = impute(rows)
    assert filled[0]["features"]["rsi14"] == pytest.approx(fills["rsi14"])
    assert all(v is not None for r in filled for v in r["features"].values())


def test_class_weights_favour_the_minority():
    rows = _rows(1000)
    for row in rows[:800]:
        row["hit_target"] = False
    weights = class_weights(rows)
    assert weights[1] > weights[0]


def test_class_weights_are_neutral_on_a_single_class():
    rows = _rows(100)
    for row in rows:
        row["hit_target"] = True
    assert class_weights(rows) == {0: 1.0, 1: 1.0}


def test_the_dataset_version_is_content_addressed():
    """M-5: a model must always name the data it learned from."""
    rows = _rows(300)
    assert dataset_version(rows) == dataset_version(list(rows))

    mutated = [dict(r) for r in rows]
    mutated[0] = {**mutated[0], "hit_target": not mutated[0]["hit_target"]}
    assert dataset_version(mutated) != dataset_version(rows)


# ================================================================ 8.3 drift


def test_psi_is_near_zero_for_an_unchanged_distribution():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 2000)
    assert population_stability_index(reference, rng.normal(0, 1, 2000)) < 0.1


def test_psi_detects_a_shifted_distribution():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 2000)
    shifted = rng.normal(1.5, 1, 2000)
    assert population_stability_index(reference, shifted) > 0.25


def test_psi_needs_enough_samples_to_judge():
    assert population_stability_index(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0


def test_a_healthy_model_shows_no_drift():
    rng = np.random.default_rng(3)
    truth = rng.random(400)
    outcomes = [bool(rng.random() < p) for p in truth]
    report = detect_drift(list(truth), outcomes, baseline_auc=0.70, baseline_brier=0.20)
    assert not report.drifted and report.severity == "none"


def test_a_model_at_chance_is_flagged_as_severe():
    rng = np.random.default_rng(5)
    predictions = list(rng.random(400))
    outcomes = [bool(rng.integers(0, 2)) for _ in range(400)]
    report = detect_drift(predictions, outcomes, baseline_auc=0.72)
    assert report.drifted and report.severity == "severe"
    assert any("chance" in r for r in report.reasons)


def test_a_fall_from_the_baseline_is_flagged():
    rng = np.random.default_rng(7)
    truth = rng.random(400)
    outcomes = [bool(rng.random() < p) for p in truth]
    report = detect_drift(list(truth), outcomes, baseline_auc=0.95)
    assert report.drifted
    assert any("fell" in r for r in report.reasons)


def test_feature_drift_is_reported_even_when_accuracy_holds():
    """The world can move before the metric does."""
    rng = np.random.default_rng(9)
    truth = rng.random(400)
    outcomes = [bool(rng.random() < p) for p in truth]

    report = detect_drift(
        list(truth), outcomes, baseline_auc=0.60,
        training_features={"rsi14": list(rng.normal(50, 10, 1000))},
        live_features={"rsi14": list(rng.normal(75, 10, 1000))},
    )
    assert report.feature_psi["rsi14"] > 0.25
    assert any("severe feature drift" in r for r in report.reasons)


def test_too_few_samples_is_reported_rather_than_guessed():
    report = detect_drift([0.5] * 10, [True] * 10)
    # The refusal is stated, but it is not drift: counting it as drift triggered
    # retrains on 'not enough data to judge'.
    assert report.insufficient and not report.drifted
    assert "below the" in report.reasons[0]


# =========================================================== 8.4 promotion


def test_a_cold_start_stays_on_the_factor_model(tmp_path):
    loop = MLOpsLoop(tmp_path)
    result = loop.run(_rows(200))
    assert not result["trained"]
    assert loop.state.stage is Stage.FACTOR_ONLY
    assert "factor composite" in result["fallback"]


def test_the_first_good_model_goes_to_shadow_not_production(tmp_path):
    """8.4: nothing goes straight to champion."""
    loop = MLOpsLoop(tmp_path)
    result = loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200))

    assert result["trained"]
    assert loop.state.stage is Stage.SHADOW
    assert loop.state.blend_weight == 0.0, "a shadow model must not influence ranking"
    assert "shadow" in result["promotion"]


def test_shadow_is_held_until_enough_live_observations(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200))

    result = loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200, seed=11))
    assert loop.state.stage is Stage.SHADOW
    assert "held in shadow" in result["promotion"]


def test_shadow_promotes_to_candidate_after_enough_observations(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200))

    rng = np.random.default_rng(3)
    loop.observe_shadow(list(rng.random(SHADOW_MIN_SAMPLES)),
                        [bool(rng.integers(0, 2)) for _ in range(SHADOW_MIN_SAMPLES)])

    loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200, seed=13))
    assert loop.state.stage is Stage.CANDIDATE
    assert 0 < loop.state.blend_weight < 1.0, "a candidate is blended, not trusted"


def test_a_model_no_better_than_chance_is_pushed_back_to_factor_only(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200))
    assert loop.state.stage is Stage.SHADOW

    noise = _rows(MIN_TRAINING_SAMPLES + 400, signal=0.0, seed=21, symbols=200)
    result = loop.run(noise)
    assert loop.state.stage is Stage.FACTOR_ONLY
    assert "indistinguishable from chance" in result["promotion"]


def test_rollback_demotes_one_rung(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.state.stage = Stage.CHAMPION
    result = loop.rollback("live AUC collapsed")
    assert result["to"] == Stage.CANDIDATE.value
    assert loop.state.stage is Stage.CANDIDATE


def test_rollback_from_the_bottom_is_safe(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.rollback("nothing to demote")
    assert loop.state.stage is Stage.FACTOR_ONLY


def test_state_survives_a_restart(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.run(_rows(MIN_TRAINING_SAMPLES + 800, symbols=200))
    stage, version = loop.state.stage, loop.state.dataset_version

    reloaded = MLOpsLoop(tmp_path)
    assert reloaded.state.stage is stage
    assert reloaded.state.dataset_version == version


# =========================================================== retrain triggers


def test_the_cold_start_triggers_a_first_training(tmp_path):
    loop = MLOpsLoop(tmp_path)
    report = detect_drift([0.5] * 200, [True, False] * 100)
    should, reason = loop.should_retrain(report, MIN_TRAINING_SAMPLES + 10)
    assert should and "cold start" in reason


def test_severe_drift_triggers_a_retrain(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.state.stage = Stage.CHAMPION

    rng = np.random.default_rng(5)
    report = detect_drift(list(rng.random(400)),
                          [bool(rng.integers(0, 2)) for _ in range(400)],
                          baseline_auc=0.72)
    should, reason = loop.should_retrain(report, 500)
    assert should and "severe drift" in reason


def test_a_healthy_model_is_left_alone(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.state.stage = Stage.CHAMPION

    rng = np.random.default_rng(3)
    truth = rng.random(400)
    report = detect_drift(list(truth), [bool(rng.random() < p) for p in truth],
                          baseline_auc=0.70)
    should, reason = loop.should_retrain(
        report, 5000, last_trained=datetime.now(timezone.utc) - timedelta(days=3)
    )
    assert not should and reason == "no trigger met"


def test_a_stale_model_is_refreshed_on_schedule(tmp_path):
    loop = MLOpsLoop(tmp_path)
    loop.state.stage = Stage.CHAMPION

    rng = np.random.default_rng(3)
    truth = rng.random(400)
    report = detect_drift(list(truth), [bool(rng.random() < p) for p in truth],
                          baseline_auc=0.70)
    should, reason = loop.should_retrain(
        report, 5000, last_trained=datetime.now(timezone.utc) - timedelta(days=45)
    )
    assert should and "monthly" in reason


# ================================================== AUC significance testing


def test_the_chance_bar_tightens_as_the_sample_grows():
    """A fixed AUC floor cannot tell skill from noise: on 1,400 rows a pure-noise
    model routinely scores 0.53."""
    small = auc_null_standard_error(50, 50)
    large = auc_null_standard_error(5000, 5000)
    assert small > large > 0


def test_a_marginal_auc_is_rejected_on_a_large_sample():
    passes, threshold = auc_beats_chance(0.5279, 700, 700)
    assert not passes
    assert 0.52 < threshold < 0.55


def test_a_genuinely_predictive_auc_passes():
    passes, _ = auc_beats_chance(0.72, 700, 700)
    assert passes


def test_a_tiny_sample_demands_a_much_higher_auc():
    """With 30 observations even 0.60 proves nothing."""
    passes, threshold = auc_beats_chance(0.60, 15, 15)
    assert not passes and threshold > 0.60


def test_degenerate_class_counts_are_handled():
    assert auc_null_standard_error(0, 100) == 0.5
    assert not auc_beats_chance(0.9, 0, 100)[0]

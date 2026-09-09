"""ML ranker training tests (P6b).

The hard part of ML on time series is not fitting - it is not fooling yourself.
These tests target the ways this pipeline could lie.
"""

from __future__ import annotations

import numpy as np
import pytest

from alphadesk.algo.training import (
    MIN_TRAINING_SAMPLES, LogisticModel, RankerTrainer, auc, purged_walk_forward,
)


def _dataset(n: int, signal: float = 1.2, seed: int = 3) -> list[dict]:
    """Synthetic outcomes where `rsi14` genuinely predicts the label."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = rng.normal(0, 1)
        noise = rng.normal(0, 1)
        hit = (signal * x + noise) > 0
        rows.append({
            "checked_at": f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
            "hit_target": bool(hit),
            "features": {
                "rsi14": 50 + 10 * x, "macd_hist": rng.normal(),
                "close_vs_ema200": rng.normal(), "adx14": 20 + rng.normal(),
                "volume_ratio_20d": 1 + abs(rng.normal(0, 0.3)),
            },
        })
    return rows


# ------------------------------------------------------------------ metrics


def test_auc_is_half_for_random_scores():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500).astype(float)
    assert auc(y, rng.random(500)) == pytest.approx(0.5, abs=0.06)


def test_auc_is_one_for_a_perfect_ranking():
    y = np.array([0.0] * 50 + [1.0] * 50)
    assert auc(y, np.arange(100, dtype=float)) == pytest.approx(1.0)


def test_auc_handles_a_single_class():
    assert auc(np.ones(10), np.random.random(10)) == 0.5


# ------------------------------------------------------------------ splitting


def test_train_always_precedes_test_with_an_embargo_gap():
    """The property that stops the future leaking into training."""
    splits = list(purged_walk_forward(1000, folds=4))
    assert splits

    for train_idx, test_idx in splits:
        assert train_idx.max() < test_idx.min(), "training data must precede test data"
        assert test_idx.min() - train_idx.max() > 1, "there must be an embargo gap"


def test_windows_expand_over_folds():
    splits = list(purged_walk_forward(1000, folds=4))
    sizes = [len(train) for train, _ in splits]
    assert sizes == sorted(sizes), "walk-forward training windows should grow"


def test_tiny_datasets_yield_no_splits():
    assert list(purged_walk_forward(20, folds=4)) == []


# ------------------------------------------------------------------ dataset


def test_a_missing_feature_is_imputed_with_the_median_not_zero():
    """GAPS M-4: `debt_equity=0` for a row where it was never measured reads
    as "no debt" - a specific, fabricated, misleadingly reassuring claim, not
    a neutral placeholder. The real adapter documents `roce`/`debt_equity` as
    frequently `None`."""
    rows = [
        {"checked_at": "2026-01-01T00:00:00+00:00", "hit_target": True,
         "features": {"rsi14": 60, "debt_equity": 2.0}},
        {"checked_at": "2026-01-02T00:00:00+00:00", "hit_target": False,
         "features": {"rsi14": 40, "debt_equity": 4.0}},
        {"checked_at": "2026-01-03T00:00:00+00:00", "hit_target": True,
         "features": {"rsi14": 55, "debt_equity": None}},  # never measured
    ]

    X, y, names = RankerTrainer.build_dataset(rows)

    assert "debt_equity" in names
    imputed_value = X[2][names.index("debt_equity")]
    assert imputed_value == pytest.approx(3.0)   # median of [2.0, 4.0], not 0.0


def test_no_missing_values_means_no_imputation_happens():
    """The fix must not perturb a fully-measured dataset."""
    rows = [
        {"checked_at": "2026-01-01T00:00:00+00:00", "hit_target": True,
         "features": {"rsi14": 60, "debt_equity": 2.0}},
        {"checked_at": "2026-01-02T00:00:00+00:00", "hit_target": False,
         "features": {"rsi14": 40, "debt_equity": 4.0}},
    ]

    X, y, names = RankerTrainer.build_dataset(rows)

    assert X[:, names.index("debt_equity")].tolist() == [2.0, 4.0]


# ------------------------------------------------------------------ model


def test_model_learns_a_real_signal():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, 3))
    y = (X[:, 0] * 2 + rng.normal(0, 0.5, 800) > 0).astype(float)

    model = LogisticModel(3)
    model.fit(X, y)
    assert auc(y, model.predict_proba(X)) > 0.85


def test_model_does_not_invent_signal_from_noise():
    """The critical negative control."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(600, 4))
    y = rng.integers(0, 2, 600).astype(float)

    model = LogisticModel(4)
    model.fit(X[:400], y[:400])
    held_out = auc(y[400:], model.predict_proba(X[400:]))
    assert 0.35 < held_out < 0.65, f"found structure in noise: AUC {held_out}"


def test_predictions_are_probabilities():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3))
    model = LogisticModel(3)
    model.fit(X, (X[:, 0] > 0).astype(float))
    p = model.predict_proba(X)
    assert p.min() >= 0.0 and p.max() <= 1.0


# ------------------------------------------------------------------ trainer


def test_training_refuses_below_the_sample_floor(tmp_path):
    report = RankerTrainer(tmp_path).train(_dataset(200))
    assert not report.trained
    assert "need" in report.reason
    assert report.samples == 200


def test_training_succeeds_on_a_real_signal(tmp_path):
    report = RankerTrainer(tmp_path).train(_dataset(MIN_TRAINING_SAMPLES + 400))
    assert report.trained
    assert report.mean_auc > 0.65, f"should learn the planted signal, got {report.mean_auc}"
    assert report.folds and all(f["test"] > 0 for f in report.folds)
    assert "rsi14" in report.feature_importance


def test_a_model_no_better_than_chance_is_not_promoted(tmp_path):
    """Noise must never ship."""
    rng = np.random.default_rng(2)
    rows = [
        {
            "checked_at": f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
            "hit_target": bool(rng.integers(0, 2)),
            "features": {"rsi14": rng.normal(50, 10), "macd_hist": rng.normal(),
                         "adx14": rng.normal(25, 5)},
        }
        for i in range(MIN_TRAINING_SAMPLES + 200)
    ]
    report = RankerTrainer(tmp_path).train(rows)
    assert report.trained
    assert not report.promoted, f"noise model promoted with AUC {report.mean_auc}"
    assert not (tmp_path / "champion.json").exists()


def test_champion_is_only_replaced_by_a_better_challenger(tmp_path):
    trainer = RankerTrainer(tmp_path)

    strong = trainer.train(_dataset(MIN_TRAINING_SAMPLES + 400, signal=1.5, seed=3))
    assert strong.promoted
    champion_auc = strong.mean_auc

    weak = trainer.train(_dataset(MIN_TRAINING_SAMPLES + 400, signal=0.35, seed=9))
    assert weak.champion_auc == pytest.approx(champion_auc)
    assert not weak.promoted, "a worse challenger must not replace the champion"


def test_promoted_champion_can_be_reloaded_and_scores(tmp_path):
    trainer = RankerTrainer(tmp_path)
    report = trainer.train(_dataset(MIN_TRAINING_SAMPLES + 400))
    assert report.promoted

    model = trainer.load_champion()
    assert model is not None
    p = model.predict_proba(np.array([[60.0, 0.5, 0.2, 25.0, 1.5]]))
    assert 0.0 <= float(p[0]) <= 1.0


def test_no_champion_returns_none(tmp_path):
    assert RankerTrainer(tmp_path).load_champion() is None

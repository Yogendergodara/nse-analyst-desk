"""Gradient-boosted tree tests (GAPS M-1).

The reason for replacing logistic regression is interactions. The first test is
the one that matters: a signal that only exists as an interaction, which a linear
model provably cannot represent.
"""

from __future__ import annotations

import numpy as np
import pytest

from alphadesk.algo.gbdt import (
    LIGHTGBM_AVAILABLE, BoosterConfig, GradientBoostedTrees, build_ranker,
)
from alphadesk.algo.training import LogisticModel, auc


def _linear(n: int = 1200, seed: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = ((2.0 * X[:, 0] + rng.normal(0, 0.5, n)) > 0).astype(float)
    return X, y


def _interaction(n: int = 2000, seed: int = 5):
    """Momentum only works when the trend is strong - an XOR-shaped signal.

    A linear model cannot express this at all; the whole point of trees.
    """
    rng = np.random.default_rng(seed)
    momentum = rng.normal(size=n)
    adx = rng.normal(size=n)
    noise = rng.normal(0, 0.3, n)
    y = ((momentum * adx) + noise > 0).astype(float)
    X = np.column_stack([momentum, adx, rng.normal(size=n), rng.normal(size=n)])
    return X, y


def _split(X, y, ratio: float = 0.7):
    cut = int(len(y) * ratio)
    return X[:cut], y[:cut], X[cut:], y[cut:]


# ============================================================ the point of it


def test_trees_learn_an_interaction_a_linear_model_cannot():
    """The concrete justification for M-1."""
    X, y = _interaction()
    X_train, y_train, X_test, y_test = _split(X, y)

    linear = LogisticModel(X.shape[1])
    linear.fit(X_train, y_train)
    linear_auc = auc(y_test, linear.predict_proba(X_test))

    trees = GradientBoostedTrees(
        BoosterConfig(n_estimators=120, max_depth=4, learning_rate=0.1)
    ).fit(X_train, y_train, ["momentum", "adx", "noise1", "noise2"])
    tree_auc = auc(y_test, trees.predict_proba(X_test))

    assert linear_auc < 0.60, f"a linear model should be near chance here, got {linear_auc}"
    assert tree_auc > 0.75, f"trees should find the interaction, got {tree_auc}"
    assert tree_auc > linear_auc + 0.15


def test_trees_still_handle_a_purely_linear_signal():
    """The upgrade must not lose ground on the easy case."""
    X, y = _linear()
    X_train, y_train, X_test, y_test = _split(X, y)

    model = GradientBoostedTrees(BoosterConfig(n_estimators=80)).fit(X_train, y_train)
    assert auc(y_test, model.predict_proba(X_test)) > 0.85


# ============================================================ negative control


def test_trees_do_not_manufacture_signal_from_noise():
    """The control that matters most: trees overfit far more eagerly than a
    linear model, so this is where a careless implementation shows up."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(1500, 6))
    y = rng.integers(0, 2, 1500).astype(float)
    X_train, y_train, X_test, y_test = _split(X, y)

    model = GradientBoostedTrees(
        BoosterConfig(n_estimators=200, max_depth=4)
    ).fit(X_train, y_train, eval_set=(X_test, y_test))

    held_out = auc(y_test, model.predict_proba(X_test))
    assert 0.40 < held_out < 0.60, f"found structure in noise: AUC {held_out}"


def test_early_stopping_trims_the_model():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1200, 5))
    y = rng.integers(0, 2, 1200).astype(float)
    X_train, y_train, X_test, y_test = _split(X, y)

    model = GradientBoostedTrees(
        BoosterConfig(n_estimators=300, early_stopping_rounds=10)
    ).fit(X_train, y_train, eval_set=(X_test, y_test))

    assert len(model.trees) < 300, "noise should stop early"
    assert len(model.trees) == model.best_iteration, "trees must be trimmed to the best"


# ============================================================ mechanics


def test_predictions_are_probabilities():
    X, y = _linear()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=40)).fit(X, y)
    p = model.predict_proba(X)
    assert p.min() >= 0.0 and p.max() <= 1.0


def test_the_base_score_matches_the_class_balance():
    """An untrained model should predict the base rate, not 0.5."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 3))
    y = (rng.random(500) < 0.3).astype(float)

    model = GradientBoostedTrees(BoosterConfig(n_estimators=1)).fit(X, y)
    assert 1 / (1 + np.exp(-model.base_score)) == pytest.approx(0.3, abs=0.05)


def test_training_loss_decreases():
    X, y = _linear()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=50)).fit(X, y)
    assert model.train_loss[-1] < model.train_loss[0]


def test_a_single_row_predicts():
    X, y = _linear()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=20)).fit(X, y)
    assert 0.0 <= float(model.predict_proba(X[0])[0]) <= 1.0


def test_min_samples_leaf_is_respected():
    X, y = _linear(400)
    model = GradientBoostedTrees(
        BoosterConfig(n_estimators=10, min_samples_leaf=50)
    ).fit(X, y)

    def leaves(node):
        if node.is_leaf:
            return [node.samples]
        return leaves(node.left) + leaves(node.right)

    for tree in model.trees:
        if not tree.is_leaf:
            assert min(leaves(tree)) >= 50


# ============================================================ explainability


def test_importance_identifies_the_real_features():
    """M-10: a driver a user can be shown."""
    X, y = _interaction()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=100)).fit(
        X, y, ["momentum", "adx", "noise1", "noise2"]
    )
    importance = model.feature_importance()
    real = importance["momentum"] + importance["adx"]
    noise = importance["noise1"] + importance["noise2"]
    assert real > noise * 2


def test_importance_sums_to_one():
    X, y = _linear()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=30)).fit(X, y)
    assert sum(model.feature_importance().values()) == pytest.approx(1.0, abs=0.01)


def test_a_single_prediction_can_be_explained():
    X, y = _interaction()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=60)).fit(
        X, y, ["momentum", "adx", "noise1", "noise2"]
    )
    explanation = model.explain(X[0], top_k=3)

    assert len(explanation) == 3
    assert all(e["direction"] in ("raises", "lowers") for e in explanation)
    assert explanation[0]["feature"] in {"momentum", "adx", "noise1", "noise2"}


# ============================================================ persistence


def test_a_model_round_trips_through_disk(tmp_path):
    X, y = _linear()
    model = GradientBoostedTrees(BoosterConfig(n_estimators=40)).fit(
        X, y, ["a", "b", "c", "d"]
    )
    before = model.predict_proba(X[:20])

    path = tmp_path / "model.json"
    model.save(path)
    reloaded = GradientBoostedTrees.load(path)

    np.testing.assert_allclose(before, reloaded.predict_proba(X[:20]), rtol=1e-9)
    assert reloaded.feature_names == ["a", "b", "c", "d"]


def test_the_serialised_form_records_what_it_is():
    X, y = _linear()
    blob = GradientBoostedTrees(BoosterConfig(n_estimators=10)).fit(X, y).to_dict()
    assert blob["implementation"] == "native"
    assert blob["n_trees"] == 10 and blob["config"]["max_depth"] == 4


# ============================================================ determinism


def test_training_is_reproducible():
    """A model that cannot be reproduced cannot be audited."""
    X, y = _linear()
    first = GradientBoostedTrees(BoosterConfig(n_estimators=30, seed=99)).fit(X, y)
    second = GradientBoostedTrees(BoosterConfig(n_estimators=30, seed=99)).fit(X, y)
    np.testing.assert_allclose(first.predict_proba(X[:50]), second.predict_proba(X[:50]))


def test_a_different_seed_gives_a_different_model():
    X, y = _linear()
    a = GradientBoostedTrees(BoosterConfig(n_estimators=30, seed=1)).fit(X, y)
    b = GradientBoostedTrees(BoosterConfig(n_estimators=30, seed=2)).fit(X, y)
    assert not np.allclose(a.predict_proba(X[:50]), b.predict_proba(X[:50]))


# ============================================================ class weights


def test_sample_weights_shift_the_decision_boundary():
    """M-3: reweighting must actually change the model, not just the metadata."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1000, 3))
    y = (rng.random(1000) < 0.15).astype(float)

    unweighted = GradientBoostedTrees(BoosterConfig(n_estimators=40)).fit(X, y)
    weights = np.where(y == 1, 6.0, 1.0)
    weighted = GradientBoostedTrees(BoosterConfig(n_estimators=40)).fit(
        X, y, sample_weight=weights
    )

    assert weighted.predict_proba(X).mean() > unweighted.predict_proba(X).mean()


# ============================================================ selection


def test_the_builder_picks_an_implementation_and_says_which():
    ranker = build_ranker(BoosterConfig(n_estimators=10))
    if LIGHTGBM_AVAILABLE:
        assert ranker.__class__.__name__ == "LightGBMRanker"
    else:
        assert isinstance(ranker, GradientBoostedTrees)


def test_both_implementations_share_one_interface():
    ranker = build_ranker()
    for method in ("fit", "predict_proba", "feature_importance"):
        assert hasattr(ranker, method)

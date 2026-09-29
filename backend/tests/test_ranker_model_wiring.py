"""Train, promote, serve (GAPS ML-1 … ML-6, ALG-6).

`test_gbdt.py` proves the booster learns. These prove the trained model reaches
the ranking — the step that was missing, since `MLRanker.predict` raised
NotImplementedError and the trainer only ever fitted a logistic.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from alphadesk.algo import gbdt, mlops, ranker
from alphadesk.algo.training import FEATURES, MIN_TRAINING_SAMPLES, RankerTrainer
from alphadesk.domain.types import FactorScores, IndicatorSet, Regime

FACTORS = {"TEST": FactorScores(symbol="TEST", momentum=0.4, quality=0.3, value=-0.2,
                                low_vol=0.1, growth=0.2, composite=0.25)}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One real training run, shared, at a reduced tree count.

    Three models across four purged folds at the production 200 estimators takes
    hours in pure Python and proves nothing this does not.
    """
    from alphadesk.algo import gbdt, ltr

    model_dir = tmp_path_factory.mktemp("models")
    trainer = RankerTrainer(model_dir)

    # Reduced but not crippled: at 25 trees the booster loses a contest it
    # wins at full size, and this file's whole point is that trees beat a
    # linear model on a non-linear signal.
    small = gbdt.BoosterConfig(n_estimators=100, max_depth=4)
    original_gbdt, original_ltr = gbdt.build_ranker, ltr.LambdaMART
    gbdt.build_ranker = lambda config=None: gbdt.GradientBoostedTrees(small)
    ltr.LambdaMART = lambda config=None, k=10: original_ltr(small, k)
    try:
        report = trainer.train(_outcomes(1400))
    finally:
        gbdt.build_ranker, ltr.LambdaMART = original_gbdt, original_ltr

    return trainer, report, model_dir


@pytest.fixture(autouse=True)
def _cold_ranker():
    """The ranker holds a module-level model; no test may inherit another's."""
    ranker._ML = ranker.MLRanker()
    yield
    ranker._ML = ranker.MLRanker()


def _outcomes(n: int, signal: bool = True, seed: int = 7) -> list[dict]:
    """Labelled rows with a genuine, learnable relationship when `signal`.

    A separable pattern matters: on pure noise both models score at chance and
    the bake-off has nothing to choose between, which tests nothing.
    """
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []

    # Batched into rebalance dates, because that is how outcomes actually
    # arrive: a cycle publishes a set of names on one day and every one of them
    # is scored against the same forward window. One row per date would make
    # the ranking task meaningless - there is nothing to rank against.
    per_date = 25

    for i in range(n):
        features = {name: float(rng.normal(0, 1)) for name in FEATURES}
        if signal:
            # An interaction, which is where trees should have the edge.
            score = (
                features["rsi14"] * features["adx14"]
                + 1.5 * features["rel_strength"]
                - features["realised_vol"]
            )
            forward = score + rng.normal(0, 0.4)
            hit = forward > 0
        else:
            forward = float(rng.normal())
            hit = bool(rng.integers(0, 2))

        rows.append({
            "features": features,
            "hit_target": hit,
            "cost_adjusted_return": forward,
            "checked_at": (start + timedelta(days=(i // per_date) * 5)).isoformat(),
        })
    return rows


# ------------------------------------------------------------------ bake-off


def test_both_models_are_fitted_and_compared(trained):
    """A swap to trees on the grounds that trees are usually better is not
    evidence. The folds are."""
    _, report, _ = trained

    assert report.trained
    assert set(report.model_comparison) == {"logistic", "gbdt", "lambdamart"}
    assert report.implementation in ("logistic", "gbdt")
    assert all("logistic_auc" in f for f in report.folds)


def test_only_folds_where_every_model_ran_count(trained):
    """The early folds of a walk-forward are too short to grow trees on.
    Averaging the logistic over five folds against the booster over the easier
    last three is a fold selection dressed up as a comparison."""
    _, report, _ = trained
    comparable = [f for f in report.folds if f["comparable"]]

    assert comparable, "no fold could run every model"
    assert all(
        f"{kind}_auc" in f
        for f in comparable
        for kind in ("logistic", "gbdt", "lambdamart")
    )
    for skipped in (f for f in report.folds if not f["comparable"]):
        assert "gbdt_auc" not in skipped
        assert skipped["note"]


def test_the_reported_auc_belongs_to_the_model_that_shipped(trained):
    _, report, _ = trained
    assert report.mean_auc == pytest.approx(
        report.model_comparison[report.implementation], abs=1e-4
    )


def test_trees_win_when_the_signal_is_an_interaction(trained):
    """The reason for adding them at all: a linear model cannot represent
    `rsi * adx`, and this dataset is built from exactly that."""
    _, report, _ = trained

    assert report.model_comparison["gbdt"] > report.model_comparison["logistic"], (
        "the booster failed to beat a logistic on an explicitly non-linear signal"
    )
    assert report.implementation in ("gbdt", "lambdamart"), (
        "a linear model won a deliberately non-linear problem"
    )


def test_a_marginal_win_is_not_enough_to_ship_the_opaque_model(tmp_path):
    """When a call goes wrong someone has to explain why it was made. Trees have
    to earn that cost with a real margin, not a rounding error."""
    from alphadesk.algo import training

    trainer = RankerTrainer(tmp_path)
    original = training.GBDT_MIN_MARGIN
    training.GBDT_MIN_MARGIN = 0.99          # nothing can clear this
    try:
        report = trainer.train(_outcomes(1400))
    finally:
        training.GBDT_MIN_MARGIN = original

    assert report.implementation == "logistic"


def test_too_few_rows_means_no_trees_at_all(tmp_path):
    """Below the floor a boosted ensemble memorises the training set, and the
    logistic is not merely safer - it is more accurate out of sample."""
    trainer = RankerTrainer(tmp_path)
    rows = _outcomes(gbdt.MIN_ROWS_FOR_TREES - 50)
    X, y, names = trainer.build_dataset(rows)

    assert trainer._fit("gbdt", X, y, names) is None
    assert trainer._fit("logistic", X, y, names) is not None


def test_training_still_refuses_a_thin_dataset(tmp_path):
    report = RankerTrainer(tmp_path).train(_outcomes(20))
    assert not report.trained
    assert str(MIN_TRAINING_SAMPLES) in report.reason


# --------------------------------------------------------------- persistence


def test_the_champion_records_which_model_it_is(trained):
    _, _, model_dir = trained
    blob = json.loads((model_dir / "champion.json").read_text())

    assert blob["implementation"] in ("logistic", "gbdt")
    assert blob["features"]
    assert blob["model_comparison"]


def test_a_saved_booster_reloads_to_identical_predictions(trained):
    """Reproducibility is the whole point of storing it. A model that scores
    differently after a restart makes every audit trail worthless."""
    trainer, report, _ = trained
    if report.implementation != "gbdt":
        pytest.skip("logistic won this bake-off")

    reloaded = trainer.load_champion()
    X = np.array([[float(v) for v in _outcomes(5, seed=99)[i]["features"].values()]
                  for i in range(5)])
    X = X[:, :len(trainer.champion_features())]

    assert isinstance(reloaded, gbdt.GradientBoostedTrees)
    first = reloaded.predict_proba(X)
    second = trainer.load_champion().predict_proba(X)
    np.testing.assert_allclose(first, second)


def test_champion_features_are_recoverable(trained):
    """Serving a model its columns in a different order produces confident
    nonsense rather than an error, so the order has to travel with it."""
    trainer, _, _ = trained

    features = trainer.champion_features()
    assert features
    assert all(f in FEATURES for f in features)


# ------------------------------------------------------------------ serving


def _indicators() -> IndicatorSet:
    return IndicatorSet(
        symbol="TEST", ts=datetime(2025, 6, 2, tzinfo=timezone.utc),
        close=100.0, ema20=99.0, ema50=97.0, ema200=90.0,
        rsi14=58.0, macd=1.2, macd_signal=0.9, macd_hist=0.3, adx14=27.0,
        atr14=2.1, bb_upper=105.0, bb_lower=95.0, vwap=99.5,
        volume_ratio_20d=1.3, rel_strength=4.0,
        dist_from_52w_high=-6.0, realised_vol=18.0,
    )


def test_a_cold_ranker_serves_the_transparent_score(tmp_path):
    """No model on disk must mean factors only, not a crash."""
    assert ranker.MLRanker(str(tmp_path)).load() is False

    out = ranker.rank(["TEST"], {"TEST": _indicators()}, {}, {"TEST": []}, Regime.NEUTRAL)

    assert out and out[0].probability == out[0].factor_probability
    assert out[0].model_probability is None
    assert out[0].model_weight == 0.0


def test_a_corrupt_model_degrades_instead_of_failing(tmp_path):
    """The failure mode this prevents: one bad artefact takes down every cycle."""
    (tmp_path / "champion.json").write_text("{ this is not json")

    ml = ranker.MLRanker(str(tmp_path))

    assert ml.load() is False
    assert ml.load_error
    assert not ml.available


def test_a_shadow_model_is_scored_but_never_acted_on(trained):
    """The stage that matters most: it has beaten the logistic on history and
    has still never seen a live market."""
    _, _, tmp_path = trained

    loop = mlops.MLOpsLoop(tmp_path)
    loop.state.stage = mlops.Stage.SHADOW
    loop._save_state()

    ranker._ML = ranker.MLRanker(str(tmp_path))
    assert ranker._ML.load()
    assert ranker._ML.available
    assert not ranker._ML.influencing, "a shadow model must not move a ranking"

    out = ranker.rank(["TEST"], {"TEST": _indicators()}, FACTORS, {"TEST": []}, Regime.NEUTRAL)

    assert out[0].model_probability is not None, "shadow means logged, not ignored"
    assert out[0].probability == out[0].factor_probability
    assert out[0].model_stage == "shadow"


def test_a_champion_model_actually_moves_the_ranking(trained):
    _, _, tmp_path = trained

    loop = mlops.MLOpsLoop(tmp_path)
    loop.state.stage = mlops.Stage.CHAMPION
    loop._save_state()

    ranker._ML = ranker.MLRanker(str(tmp_path))
    ranker._ML.load()

    out = ranker.rank(["TEST"], {"TEST": _indicators()}, FACTORS, {"TEST": []}, Regime.NEUTRAL)
    candidate = out[0]

    assert ranker._ML.influencing
    assert candidate.model_weight == 1.0
    assert candidate.model_probability is not None
    assert candidate.probability == pytest.approx(candidate.model_probability, abs=1e-3)


def test_a_candidate_model_is_blended_not_trusted(trained):
    _, _, tmp_path = trained

    loop = mlops.MLOpsLoop(tmp_path)
    loop.state.stage = mlops.Stage.CANDIDATE
    loop._save_state()

    ranker._ML = ranker.MLRanker(str(tmp_path))
    ranker._ML.load()

    candidate = ranker.rank(
        ["TEST"], {"TEST": _indicators()}, FACTORS, {"TEST": []}, Regime.NEUTRAL
    )[0]

    weight = candidate.model_weight
    assert 0.0 < weight < 1.0
    expected = (1 - weight) * candidate.factor_probability + weight * candidate.model_probability
    assert candidate.probability == pytest.approx(expected, abs=1e-3)


def test_both_halves_of_the_score_are_reported(tmp_path):
    """A rank has to be explainable after the fact: which part came from rules
    you can read, and which from the model."""
    out = ranker.rank(["TEST"], {"TEST": _indicators()}, {}, {"TEST": []}, Regime.NEUTRAL)[0]

    assert 0.0 <= out.factor_probability <= 1.0
    assert out.model_stage
    assert isinstance(out.model_weight, float)


def test_a_model_that_throws_at_serving_time_does_not_stop_the_cycle(tmp_path):
    """A cycle that dies because one prediction raised is a worse outage than a
    cycle that quietly falls back to factors and says so."""
    class _Exploding:
        def predict_proba(self, X):
            raise RuntimeError("bad tensor shape")

    ml = ranker.MLRanker(str(tmp_path))
    ml.model = _Exploding()
    ml.features = FEATURES
    ml.medians = {f: 0.0 for f in FEATURES}     # so the model really is reached
    ml.weight = 1.0
    ranker._ML = ml

    out = ranker.rank(["TEST"], {"TEST": _indicators()}, FACTORS, {"TEST": []}, Regime.NEUTRAL)

    assert out and out[0].probability == out[0].factor_probability
    assert out[0].model_probability is None


# --------------------------------------------------- unmeasured features (A10)


def test_a_stock_with_no_factor_data_is_not_scored_on_zeros(trained):
    """Five of the model's inputs are factor sleeves. With no factors, serving
    used to fill them with 0.0 - a specific, fabricated reading - and score the
    stock anyway. It must say it cannot, and fall back to the factor score."""
    _, _, tmp_path = trained
    loop = mlops.MLOpsLoop(tmp_path)
    loop.state.stage = mlops.Stage.CHAMPION
    loop._save_state()

    ranker._ML = ranker.MLRanker(str(tmp_path))
    ranker._ML.load()
    out = ranker.rank(["TEST"], {"TEST": _indicators()}, {}, {"TEST": []}, Regime.NEUTRAL)

    assert out[0].model_probability is None
    assert out[0].probability == out[0].factor_probability
    assert ranker._ML.unmeasured_skipped == 1


def test_an_unmeasured_input_is_imputed_with_the_training_median_not_zero(trained):
    _, _, tmp_path = trained
    ml = ranker.MLRanker(str(tmp_path))
    assert ml.load()

    seen = {}

    class _Spy:
        def predict_proba(self, X):
            seen["row"] = dict(zip(ml.features, X[0]))
            return [0.5]

    ml.model = _Spy()
    ranker._ML = ml
    ranker.rank(["TEST"], {"TEST": _indicators()}, FACTORS, {"TEST": []}, Regime.NEUTRAL)

    medians = json.loads((tmp_path / "champion.json").read_text())["feature_medians"]
    assert "vix" in seen["row"], "the champion should have been trained on vix"
    assert seen["row"]["vix"] == pytest.approx(medians["vix"])
    assert seen["row"]["vix"] != 0.0


def test_a_model_with_no_recorded_medians_refuses_rather_than_guess():
    """A champion trained before medians were persisted cannot impute honestly."""
    ml = ranker.MLRanker()
    ml.model, ml.features, ml.medians = object(), ["rsi14", "vix"], {}
    assert ml.predict([{"rsi14": 50.0, "vix": None}]) == [None]

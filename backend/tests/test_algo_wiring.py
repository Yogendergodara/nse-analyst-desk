"""The new algorithms, reaching the pipeline.

`test_ic.py`, `test_ltr.py` and `test_forensics.py` prove the algorithms are
correct in isolation. These prove they run: that the backtest measures its own
factors, that the quality sleeve uses gross profitability, and that LambdaMART
is a real entrant in the bake-off rather than a file nobody imports.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import factors
from alphadesk.algo.training import FEATURES, RankerTrainer
from alphadesk.domain.types import IndicatorSet
from alphadesk.services.backtest import Backtester


def _indicators(symbol: str, close: float = 100.0) -> IndicatorSet:
    return IndicatorSet(
        symbol=symbol, ts=datetime(2025, 6, 2, tzinfo=timezone.utc),
        close=close, ema20=99.0, ema50=97.0, ema200=90.0, rsi14=58.0,
        macd=1.2, macd_signal=0.9, macd_hist=0.3, adx14=27.0, atr14=2.1,
        bb_upper=105.0, bb_lower=95.0, vwap=99.5, volume_ratio_20d=1.3,
        rel_strength=4.0, dist_from_52w_high=-6.0, realised_vol=18.0,
    )


# ===========================================================================
# Gross profitability (ALGORITHMS.md P0 #1)
# ===========================================================================


def test_gross_profitability_is_computed_from_the_statement():
    assert factors.gross_profitability(
        {"revenue": 8000, "gross_profit": 3000, "total_assets": 10000}
    ) == pytest.approx(0.3)


def test_it_falls_back_to_revenue_minus_cogs():
    """Not every vendor reports gross profit as a line item."""
    assert factors.gross_profitability(
        {"revenue": 8000, "cogs": 5000, "total_assets": 10000}
    ) == pytest.approx(0.3)


def test_a_statement_that_cannot_support_it_returns_none():
    """None, not 0.0 — which would rank a company with no filing alongside a
    genuinely unprofitable one."""
    for statement in (None, {}, {"revenue": 100}, {"revenue": 1, "total_assets": 0}):
        assert factors.gross_profitability(statement) is None


def test_the_quality_sleeve_prefers_gross_profitability_when_available():
    """Novy-Marx: gross profit sits above every line management has discretion
    over. Depreciation policy and provisioning move ROCE without changing how
    profitable the business is."""
    ratios = {"roce": 20.0, "debt_equity": 0.5}
    strong = {"revenue": 8000, "gross_profit": 4000, "total_assets": 10000}
    weak = {"revenue": 8000, "gross_profit": 400, "total_assets": 10000}

    assert factors._quality_raw("X", ratios, strong) > factors._quality_raw("X", ratios, weak)


def test_two_companies_with_identical_roce_are_separated_by_gross_profit():
    """The distinction the old quality sleeve could not draw at all."""
    ratios = {"roce": 18.0, "debt_equity": 0.4}

    high = factors._quality_raw(
        "A", ratios, {"revenue": 9000, "gross_profit": 4500, "total_assets": 10000}
    )
    low = factors._quality_raw(
        "B", ratios, {"revenue": 9000, "gross_profit": 900, "total_assets": 10000}
    )

    assert high != low
    assert high > low


def test_no_statement_still_produces_a_quality_score():
    """A missing filing must not make the sleeve unusable for that name."""
    value = factors._quality_raw("X", {"roce": 20.0, "debt_equity": 0.5}, None)
    assert value == pytest.approx(20.0 - 2.5)


def test_gross_profitability_reaches_the_computed_factors():
    """Six names, because a sector with fewer than five members is scored 0.0
    by design - there is no meaningful internal distribution to z-score."""
    names = [f"S{i}" for i in range(6)]
    indicators = {n: _indicators(n) for n in names}
    sectors = dict.fromkeys(names, "IT")
    ratios = {n: {"roce": 18.0, "debt_equity": 0.4} for n in names}

    # Identical ROCE across all six; gross profitability rises with the index.
    financials = {
        n: {"revenue": 9000, "gross_profit": 500 + 800 * i, "total_assets": 10000}
        for i, n in enumerate(names)
    }

    scored = factors.compute(indicators, sectors, ratios, financials=financials)

    assert scored["S5"].quality > scored["S0"].quality, (
        "identical ROCE, very different gross profitability, same score"
    )
    assert len({round(s.quality, 6) for s in scored.values()}) > 1


def test_an_unmeasured_ratio_falls_back_instead_of_crashing_the_cycle():
    """The failure this test exists for: the real (yfinance) adapter always
    returns `"roce": None` - "Yahoo has no ROCE" - and often `"debt_equity":
    None` and `"pe": None` too. `ratios.get("roce", 15.0)` only substitutes the
    default when the *key* is absent; against `{"roce": None, ...}` it still
    returns `None`, and `float(None)` crashed the entire analysis cycle (a
    bare 500) the moment MARKET_ADAPTER=yfinance carried real, sparse
    fundamentals - not a rare edge case, the normal shape of real data."""
    names = [f"S{i}" for i in range(6)]
    indicators = {n: _indicators(n) for n in names}
    sectors = dict.fromkeys(names, "IT")
    ratios = {
        n: {"roce": None, "debt_equity": None, "pe": None, "rev_growth_yoy": None}
        for n in names
    }

    scored = factors.compute(indicators, sectors, ratios)

    assert len(scored) == len(names)
    assert all(np.isfinite(s.quality) and np.isfinite(s.value) for s in scored.values())


# ===========================================================================
# IC in the backtest
# ===========================================================================


@pytest.fixture(scope="module")
def replay():
    adapter = get_adapter("mock", 40)
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=10).run(
        index.index[220], index.index[-12], step_sessions=5
    )
    return result


def test_the_backtest_collects_a_factor_panel(replay):
    assert replay.factor_panels
    assert set(replay.factor_panels) >= {
        "momentum", "quality", "value", "low_vol", "growth", "composite",
        "rank_probability",
    }
    assert replay.forward_prices


def test_the_backtest_measures_its_own_factors(replay):
    """It knew what it picked and what happened, and never asked the prior
    question: was the signal it ranked on predictive at all?"""
    report = replay.factor_ic(horizon_days=10)

    assert report["measured"] is True
    assert report["factors"]
    for name, entry in report["factors"].items():
        assert "mean_ic" in entry and "p_value" in entry, name
        assert "verdict" in entry


def test_every_sleeve_produces_a_real_number(replay):
    """The bug this caught: the backtest called `factors.compute` without
    fundamentals, so quality, value and growth were the same default for every
    stock — constant, therefore no ordering, therefore three of five sleeves
    contributed nothing. The IC report showed them as nan."""
    report = replay.factor_ic(horizon_days=10)

    for name in ("momentum", "quality", "value", "low_vol", "growth"):
        entry = report["factors"][name]
        assert entry["n_periods"] > 0, f"{name} was never measurable"
        assert not np.isnan(entry["mean_ic"]), f"{name} is constant across the universe"


def test_the_ic_report_is_corrected_for_multiple_testing(replay):
    """Seven factors are tested together. Reporting the best uncorrected finds
    a 'significant' one in noise about a third of the time."""
    report = replay.factor_ic(horizon_days=10)

    assert "survivors" in report
    assert "corrected" in report["note"]
    for entry in report["factors"].values():
        if entry["interpretable"]:
            assert entry["survives_fdr"] in (True, False)


def test_residual_momentum_is_tested_beside_plain_momentum(replay):
    """H24 wired: the IC report measures both, corrected together with every other factor, so one
    can only replace the other on evidence."""
    report = replay.factor_ic(horizon_days=10)
    for name in ("residual_momentum", "momentum_12_1"):
        entry = report["factors"][name]
        assert entry["n_periods"] > 0, f"{name} was never measured"
        assert entry["survives_fdr"] in (True, False, None)


def test_a_backtest_with_no_history_reports_that_rather_than_guessing():
    from alphadesk.services.backtest import BacktestResult

    report = BacktestResult().factor_ic()
    assert report["measured"] is False
    assert report["reason"]


def test_dates_where_nothing_was_picked_still_count_as_observations():
    """A date the screen rejected everything is a valid observation of the
    factors. Dropping it would bias the IC toward dates that happened to
    produce trades."""
    adapter = get_adapter("mock", 40)
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=10).run(
        index.index[220], index.index[-12], step_sessions=5
    )
    assert len(result.forward_prices) >= result.rebalances


# ===========================================================================
# LambdaMART in the bake-off
# ===========================================================================


def _ranking_outcomes(dates=60, per_date=25, seed=7):
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for d in range(dates):
        when = (start + timedelta(days=d * 5)).isoformat()
        for _ in range(per_date):
            features = {name: float(rng.normal(0, 1)) for name in FEATURES}
            score = (
                features["rsi14"] * features["adx14"]
                + 1.5 * features["rel_strength"]
                - features["realised_vol"]
            )
            forward = score + rng.normal(scale=0.5)
            rows.append({
                "features": features, "hit_target": forward > 0,
                "cost_adjusted_return": forward, "checked_at": when,
            })
    return rows


@pytest.fixture(scope="module")
def bakeoff(tmp_path_factory):
    """One shared bake-off, deliberately small.

    The native booster is pure Python, so a full-size run costs minutes and
    proves nothing the smaller one does not: this checks that three models
    entered, were scored on matched folds, and reported both metrics.
    """
    from alphadesk.algo import gbdt, ltr

    trainer = RankerTrainer(tmp_path_factory.mktemp("models"))
    small = gbdt.BoosterConfig(n_estimators=25, max_depth=3)
    original_gbdt, original_ltr = gbdt.build_ranker, ltr.LambdaMART

    gbdt.build_ranker = lambda config=None: gbdt.GradientBoostedTrees(small)
    ltr.LambdaMART = lambda config=None, k=10: original_ltr(small, k)
    try:
        # 1500 rows: below this the early walk-forward folds fall under
        # MIN_ROWS_FOR_TREES and no fold has all three models in it.
        report = trainer.train(_ranking_outcomes(dates=60, per_date=25))
    finally:
        gbdt.build_ranker, ltr.LambdaMART = original_gbdt, original_ltr

    return trainer, report


def test_all_three_models_enter_the_bake_off(bakeoff):
    _, report = bakeoff
    assert report.trained
    assert set(report.model_comparison) == {"logistic", "gbdt", "lambdamart"}


def test_a_fold_only_counts_when_every_model_ran(bakeoff):
    """Averaging the logistic over five folds against the booster over the
    easier last three is a fold selection dressed up as a comparison."""
    _, report = bakeoff
    for fold in report.folds:
        if fold["comparable"]:
            for kind in ("logistic", "gbdt", "lambdamart"):
                assert f"{kind}_auc" in fold, f"{kind} missing from a comparable fold"


def test_ndcg_is_reported_alongside_auc(bakeoff):
    """LambdaMART optimises NDCG, so judging it on AUC alone grades it on a
    metric it was not trained for. Both are reported so the choice is visible."""
    _, report = bakeoff
    comparable = [f for f in report.folds if f["comparable"]]

    assert comparable
    for fold in comparable:
        for kind in ("logistic", "gbdt", "lambdamart"):
            assert f"{kind}_ndcg10" in fold
            assert 0.0 <= fold[f"{kind}_ndcg10"] <= 1.0


def test_the_dataset_carries_decision_dates():
    """Ranking needs groups: "of the names considered on this date, which
    should have been on top"."""
    rows = _ranking_outcomes(dates=5, per_date=4)
    dates = RankerTrainer.decision_dates(rows)

    assert len(dates) == len(rows)
    assert len(set(dates.tolist())) == 5


def test_the_dataset_carries_a_continuous_outcome():
    """The binary hit/miss label throws away the difference between the best
    name of the month and a marginal one."""
    rows = _ranking_outcomes(dates=5, per_date=4)
    forward = RankerTrainer.forward_scores(rows)

    assert len(forward) == len(rows)
    assert len(set(forward.tolist())) > 2, "the outcome collapsed to a binary label"


def test_a_missing_return_falls_back_to_the_binary_label():
    rows = [
        {"features": {n: 0.0 for n in FEATURES}, "hit_target": True, "checked_at": "2024-01-01"},
        {"features": {n: 0.0 for n in FEATURES}, "hit_target": False, "checked_at": "2024-01-01"},
    ]
    assert RankerTrainer.forward_scores(rows).tolist() == [1.0, -1.0]


def test_a_winning_lambdamart_can_actually_be_saved_and_reloaded(tmp_path):
    """A model that wins the bake-off and cannot be persisted would be silently
    dropped - the promotion path has to work for all three."""
    from alphadesk.algo import ltr

    trainer = RankerTrainer(tmp_path)
    X, y, names = trainer.build_dataset(_ranking_outcomes())
    rows = _ranking_outcomes()
    groups = trainer.decision_dates(rows)
    forward = trainer.forward_scores(rows)


    model = trainer._fit(
        "lambdamart", X, y, names, groups=groups, forward=forward,
    )
    assert model is not None

    restored = ltr.from_dict(model.to_dict())
    np.testing.assert_allclose(model.predict(X[:30]), restored.predict(X[:30]))


def test_lambdamart_declines_a_fold_it_cannot_learn_from(tmp_path):
    """Two dates means memorising the two it saw."""
    trainer = RankerTrainer(tmp_path)
    rows = _ranking_outcomes(dates=2, per_date=25)
    X, y, names = trainer.build_dataset(rows)

    model = trainer._fit(
        "lambdamart", X, y, names,
        groups=trainer.decision_dates(rows), forward=trainer.forward_scores(rows),
    )
    assert model is None


def test_an_unknown_model_kind_is_an_error_not_a_silent_skip(tmp_path):
    trainer = RankerTrainer(tmp_path)
    X, y, names = trainer.build_dataset(_ranking_outcomes(dates=30))

    with pytest.raises(ValueError):
        trainer._fit("transformer", X, y, names)

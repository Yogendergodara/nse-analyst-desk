"""Portfolio construction (ALGORITHMS.md P0 #7, P1 #17, P2 #26).

Until this existed, every position was sized alone: a risk budget, an ATR stop,
a quantity. Nobody asked what ten of them added up to. Ten names each risking
1% is not a 10% budget if six are the same bet — and per-position sizing cannot
see that, because correlation is a property of the set.

These tests build portfolios with a *known* structure — a correlated block and
some independent names — so the assertions are about what the method should do
to that structure, not about whatever number it happens to produce.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import portfolio as pf


@pytest.fixture
def structured():
    """Three names on one bet, two independent, one of them much calmer."""
    rng = np.random.default_rng(7)
    n = 300
    market = rng.normal(0, 0.010, n)

    return pd.DataFrame({
        "A1": market * 1.2 + rng.normal(0, 0.003, n),
        "A2": market * 1.1 + rng.normal(0, 0.003, n),
        "A3": market * 1.3 + rng.normal(0, 0.003, n),
        "B": rng.normal(0, 0.012, n),
        "C": rng.normal(0, 0.006, n),          # calmest
    })


# ===========================================================================
# HRP
# ===========================================================================


def test_weights_sum_to_one(structured):
    assert pf.hrp_weights(structured).sum() == pytest.approx(1.0)


def test_it_never_inverts_the_covariance_matrix():
    """The whole reason for HRP. With 15 names and 60 observations an inverted
    covariance is mostly amplified estimation error, which is what produces the
    large confident weights that fail out of sample."""
    import inspect

    source = inspect.getsource(pf)
    for forbidden in ("np.linalg.inv", "np.linalg.pinv", "linalg.solve"):
        assert forbidden not in source, f"HRP must not use {forbidden}"


def test_a_correlated_block_shares_one_bet_between_its_members(structured):
    """Three names moving together should not each receive a full position:
    that is one bet held three times."""
    weights = pf.hrp_weights(structured)
    block = weights[["A1", "A2", "A3"]].sum()

    assert block < 3 * weights[["B", "C"]].mean() * 1.6, (
        f"the correlated block took {block:.2f} - it is being treated as three "
        "independent positions"
    )


def test_it_diversifies_better_than_equal_weight(structured):
    """If it cannot beat equal weight on the volatility of a portfolio with an
    obvious correlated block, it is not earning its complexity."""
    weights = pf.hrp_weights(structured)
    equal = pd.Series(1.0 / len(structured.columns), index=structured.columns)

    assert pf.portfolio_volatility(structured, weights) < pf.portfolio_volatility(
        structured, equal
    )


def test_the_calmer_of_two_independent_names_gets_more(structured):
    weights = pf.hrp_weights(structured)
    assert weights["C"] > weights["B"], "the higher-volatility name was favoured"


def test_a_single_candidate_takes_the_whole_book():
    returns = pd.DataFrame({"ONLY": np.random.default_rng(0).normal(0, 0.01, 100)})
    assert pf.hrp_weights(returns)["ONLY"] == pytest.approx(1.0)


def test_no_candidates_is_an_empty_book_not_a_crash():
    assert pf.hrp_weights(pd.DataFrame()).empty


def test_a_constant_series_does_not_break_the_split():
    """A stock that did not move has no variance and cannot be risk-sized.
    Sizing it anyway would divide by zero somewhere."""
    rng = np.random.default_rng(3)
    returns = pd.DataFrame({
        "MOVES": rng.normal(0, 0.01, 100),
        "FROZEN": np.zeros(100),
        "ALSO": rng.normal(0, 0.01, 100),
    })

    weights = pf.hrp_weights(returns)
    assert np.isfinite(weights).all()
    assert weights.sum() == pytest.approx(1.0)


def test_the_ordering_places_similar_names_together(structured):
    """Without it, bisection splits an arbitrary list into two arbitrary
    mixtures rather than into two bets."""
    order = pf.quasi_diagonal_order(structured.corr())

    positions = {name: i for i, name in enumerate(order)}
    block = sorted(positions[n] for n in ("A1", "A2", "A3"))
    assert block[2] - block[0] == 2, f"the correlated block was split up: {order}"


# ===========================================================================
# position caps
# ===========================================================================


def test_no_position_exceeds_the_cap(structured):
    weights = pf.hrp_weights(structured, max_weight=0.30)
    assert weights.max() <= 0.30 + 1e-9


def test_capping_does_not_oscillate():
    """The obvious implementation - cap the offenders, spread the excess over
    everyone under the line - hands it straight back to the name just pinned at
    the cap. 0.9/0.05/0.05 settles at 0.25/0.375/0.375, which honours nothing.
    """
    weights = pd.Series({"a": 0.45, "b": 0.45, "c": 0.05, "d": 0.05})

    capped = pf.cap_weights(weights, 0.30)

    assert capped.max() <= 0.30 + 1e-9
    assert capped.sum() == pytest.approx(1.0)


def test_an_unreachable_cap_falls_back_rather_than_pretending():
    """Three names cannot each stay under 25% and still sum to 1. Returning
    uncapped weights while claiming a cap would be the worst option."""
    weights = pd.Series({"a": 0.9, "b": 0.05, "c": 0.05})

    capped = pf.cap_weights(weights, 0.25)

    assert capped.sum() == pytest.approx(1.0)
    assert capped.nunique() == 1, "the closest feasible book is equal weight"


def test_weights_already_inside_the_cap_are_left_alone():
    weights = pd.Series({"a": 0.3, "b": 0.4, "c": 0.3})
    pd.testing.assert_series_equal(pf.cap_weights(weights, 0.5), weights)


# ===========================================================================
# volatility targeting
# ===========================================================================


def test_portfolio_volatility_is_not_the_average_of_the_parts(structured):
    """The gap between those two numbers *is* the diversification, and it is
    the reason to build a portfolio rather than a list."""
    equal = pd.Series(1.0 / len(structured.columns), index=structured.columns)

    portfolio = pf.portfolio_volatility(structured, equal)
    average = float((structured.std() * np.sqrt(pf.TRADING_DAYS) * equal).sum())

    assert portfolio < average


def test_a_volatile_book_is_scaled_down(structured):
    weights = pf.hrp_weights(structured)
    scaled = pf.target_volatility(weights, structured, target=0.05)

    assert scaled.scale < 1.0
    assert scaled.gross_exposure < 1.0
    assert "cut" in scaled.reason


def test_a_calm_book_is_never_levered_up(structured):
    """Scaling above 1.0 means borrowing. This product does not do that and is
    not licensed to advise on it."""
    weights = pf.hrp_weights(structured)
    scaled = pf.target_volatility(weights, structured, target=0.99)

    assert scaled.scale == pytest.approx(1.0)
    assert scaled.gross_exposure <= 1.0 + 1e-9
    assert "not levered up" in scaled.reason


def test_scaling_hits_the_target_when_it_can(structured):
    weights = pf.hrp_weights(structured)
    realised = pf.portfolio_volatility(structured, weights)
    target = realised / 2

    scaled = pf.target_volatility(weights, structured, target=target)

    assert pf.portfolio_volatility(structured, scaled.weights) == pytest.approx(
        target, rel=1e-6
    )


def test_a_book_with_no_measurable_volatility_is_left_alone():
    returns = pd.DataFrame({"A": np.zeros(100), "B": np.zeros(100)})
    weights = pd.Series({"A": 0.5, "B": 0.5})

    scaled = pf.target_volatility(weights, returns)

    assert scaled.scale == 1.0
    assert "no measurable volatility" in scaled.reason


# ===========================================================================
# cost-aware rebalancing
# ===========================================================================


def test_a_rebalance_that_cannot_pay_for_itself_is_refused():
    """We modelled Indian costs carefully from the start and never optimised
    against them: a 0.4% improvement happily incurred 0.9% of cost."""
    current = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.2, "B": 0.8})

    plan = pf.plan_rebalance(current, target, expected_benefit_pct=0.05)

    assert not plan.worth_doing
    assert "does not clear" in plan.reason


def test_a_rebalance_that_clearly_pays_is_approved():
    current = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.2, "B": 0.8})

    plan = pf.plan_rebalance(current, target, expected_benefit_pct=5.0)

    assert plan.worth_doing
    assert plan.turnover > 0
    assert plan.trades


def test_small_drift_is_left_alone():
    """Weights drift by a few basis points constantly. Trading every drift is
    how a strategy pays its entire edge to the exchange."""
    current = pd.Series({"A": 0.50, "B": 0.50})
    target = pd.Series({"A": 0.505, "B": 0.495})

    plan = pf.plan_rebalance(current, target, expected_benefit_pct=99.0)

    assert not plan.worth_doing
    assert plan.turnover == 0
    assert "no-trade band" in plan.reason


def test_a_benefit_must_beat_cost_by_a_margin_not_merely_equal_it():
    """Requiring only break-even authorises trades whose expected gain is
    entirely inside the error of the estimate."""
    current = pd.Series({"A": 1.0, "B": 0.0})
    target = pd.Series({"A": 0.0, "B": 1.0})

    cost = pf.plan_rebalance(current, target, expected_benefit_pct=0.0).cost_pct
    marginal = pf.plan_rebalance(current, target, expected_benefit_pct=cost)
    clear = pf.plan_rebalance(
        current, target, expected_benefit_pct=cost * pf.MIN_BENEFIT_MULTIPLE
    )

    assert not marginal.worth_doing
    assert clear.worth_doing


def test_a_new_name_counts_as_turnover():
    current = pd.Series({"A": 1.0})
    target = pd.Series({"A": 0.5, "NEW": 0.5})

    plan = pf.plan_rebalance(current, target, expected_benefit_pct=99.0)

    assert "NEW" in plan.trades
    assert plan.turnover == pytest.approx(1.0)


# ===========================================================================
# end to end
# ===========================================================================


def test_allocate_produces_a_complete_book(structured):
    allocation = pf.allocate(structured)

    assert allocation.method == "hrp"
    assert allocation.weights
    assert sum(allocation.weights.values()) <= 1.0 + 1e-9
    assert allocation.scaled is not None


def test_too_little_history_falls_back_to_equal_weight():
    """A covariance from twenty observations is not a better answer than equal
    weight, it is a worse one wearing a suit."""
    rng = np.random.default_rng(1)
    returns = pd.DataFrame({c: rng.normal(0, 0.01, 20) for c in ("A", "B", "C")})

    allocation = pf.allocate(returns)

    assert allocation.method == "equal_weight"
    assert len(set(round(v, 6) for v in allocation.weights.values())) == 1
    assert "too few" in allocation.diagnostics["reason"]


def test_a_book_not_worth_rebalancing_is_reported_as_held(structured):
    current = pd.Series({c: 1.0 / len(structured.columns) for c in structured.columns})

    allocation = pf.allocate(structured, current=current, expected_benefit_pct=0.0)

    assert allocation.rebalance is not None
    assert not allocation.rebalance.worth_doing
    assert allocation.diagnostics.get("held") is True
    assert allocation.weights == {k: float(v) for k, v in current.items()}


def test_effective_positions_exposes_false_diversification():
    """Ten names is not ten positions if one of them is most of the book, and
    this is the number to show someone who thinks they are diversified."""
    even = pd.Series([0.1] * 10, index=[f"S{i}" for i in range(10)])
    lopsided = pd.Series([0.6] + [0.4 / 9] * 9, index=[f"S{i}" for i in range(10)])

    assert pf.effective_positions(even) == pytest.approx(10.0)
    assert pf.effective_positions(lopsided) < 3.0


def test_the_diagnostics_state_what_was_gained(structured):
    allocation = pf.allocate(structured)

    assert "effective_positions" in allocation.diagnostics
    assert allocation.diagnostics["vol_vs_equal_weight"] < 0, (
        "HRP should reduce volatility against equal weight on this structure"
    )


def test_an_empty_universe_is_handled():
    allocation = pf.allocate(pd.DataFrame())
    assert allocation.weights == {}
    assert allocation.method == "none"


def test_the_allocation_serialises(structured):
    blob = pf.allocate(structured).to_dict()
    assert set(blob) >= {"method", "weights", "scaling", "diagnostics"}

"""Lead-lag, HMM regimes, Black-Litterman and Kalman beta.

ALGORITHMS.md P1 #8, P1 #13, P2 #24, #25, #29, #32.

The lead-lag tests are mostly about the null. Fifty stocks give 2,450 ordered
pairs at each of several lags, and testing all of them and keeping whatever
looks significant is how you discover that Tuesday predicts Wednesday in a
table of random numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import leadlag as ll
from alphadesk.algo import regime_hmm as hmm
from alphadesk.algo import views as vw


# ===========================================================================
# Lead-lag network
# ===========================================================================


@pytest.fixture
def planted():
    """LEADER at t-1 drives FOLLOWER at t; eight other names are pure noise."""
    rng = np.random.default_rng(7)
    n = 400
    leader = rng.normal(0, 0.02, n)
    follower = np.empty(n)
    follower[0] = rng.normal(0, 0.02)
    follower[1:] = 0.6 * leader[:-1] + rng.normal(0, 0.015, n - 1)

    return pd.DataFrame({
        "LEADER": leader, "FOLLOWER": follower,
        **{f"N{i}": rng.normal(0, 0.02, n) for i in range(8)},
    })


def test_a_planted_lead_lag_link_is_found(planted):
    network = ll.build_network(planted)

    links = [(link.leader, link.follower, link.lag) for link in network.links]
    assert ("LEADER", "FOLLOWER", 1) in links


def test_pure_noise_produces_an_empty_network():
    """The result that matters. An empty network on data with no lead-lag
    structure is correct, not a failure."""
    rng = np.random.default_rng(3)
    noise = pd.DataFrame({f"S{i}": rng.normal(0, 0.02, 400) for i in range(12)})

    network = ll.build_network(noise)

    assert network.tested > 300, "the grid should be large enough to be a real test"
    assert network.survived == 0, f"{network.survived} spurious links survived"


def test_the_direction_is_not_symmetric(planted):
    """If FOLLOWER also 'leads' LEADER, the lag is not being applied and this is
    measuring contemporaneous co-movement, which every pair in one market has."""
    network = ll.build_network(planted)

    reversed_links = [
        link for link in network.links
        if link.leader == "FOLLOWER" and link.follower == "LEADER"
    ]
    assert not reversed_links


def test_the_leader_is_read_strictly_from_the_past(planted):
    """The slice is the whole point. Aligning at the same index measures
    co-movement and predicts nothing."""
    correlation = ll._lagged_correlation(
        planted["LEADER"].to_numpy(), planted["FOLLOWER"].to_numpy(), lag=1
    )
    assert correlation is not None
    assert correlation[0] > 0.4

    # The reverse direction at the same lag carries no such relationship.
    reverse = ll._lagged_correlation(
        planted["FOLLOWER"].to_numpy(), planted["LEADER"].to_numpy(), lag=1
    )
    assert abs(reverse[0]) < 0.2


def test_a_lag_of_zero_is_refused():
    values = np.random.default_rng(0).normal(size=200)
    assert ll._lagged_correlation(values, values, lag=0) is None


def test_too_little_overlap_yields_nothing():
    short = np.random.default_rng(0).normal(size=20)
    assert ll._lagged_correlation(short, short, lag=1) is None


def test_a_significant_but_tiny_link_is_still_rejected():
    """With enough observations a correlation of 0.02 is 'significant' and
    worth nothing."""
    assert ll.MIN_ABS_CORRELATION > 0.05


def test_no_follower_takes_more_than_the_cap(planted):
    """A stock predicted by forty others is not being predicted, it is being
    averaged."""
    network = ll.build_network(planted)
    assert len(network.leaders_of("FOLLOWER")) <= ll.MAX_LEADERS


def test_the_signal_is_signed_by_the_correlation():
    """A negative link means the leader's rise predicts the follower's fall -
    a real pattern in substitute pairs that must not read as a positive push."""
    network = ll.Network(links=[
        ll.Link("L", "F", 1, correlation=-0.5, t_stat=-9.0, p_value=1e-9, observations=300)
    ])
    recent = pd.DataFrame({"L": [0.0, 0.05], "F": [0.0, 0.0]})

    assert ll.signal(network, recent)["F"] < 0


def test_a_stock_with_no_leaders_gets_no_view():
    """0.0 here means no view, which is a different statement from a neutral
    prediction and is the honest one."""
    network = ll.Network(links=[])
    recent = pd.DataFrame({"A": [0.01, 0.02], "B": [0.01, 0.02]})

    assert ll.signal(network, recent) == {"A": 0.0, "B": 0.0}


def test_describe_says_plainly_when_nothing_leads_a_stock():
    described = ll.describe(ll.Network(links=[]), "ORPHAN")
    assert described["has_leaders"] is False
    assert "survived correction" in described["note"]


def test_a_single_symbol_cannot_form_a_network():
    solo = pd.DataFrame({"ONLY": np.random.default_rng(0).normal(size=300)})
    assert ll.build_network(solo).survived == 0


# ===========================================================================
# HMM regimes
# ===========================================================================


@pytest.fixture
def regime_series():
    """Two long calm/volatile stretches, each genuinely persistent."""
    rng = np.random.default_rng(11)
    parts = [
        rng.normal(0.0008, 0.008, 400),
        rng.normal(-0.0015, 0.025, 150),
        rng.normal(0.0010, 0.007, 350),
        rng.normal(-0.0020, 0.030, 120),
    ]
    return pd.Series(np.concatenate(parts))


def test_it_reports_a_distribution_not_a_verdict(regime_series):
    """Regimes are inferred, not observed, and the inference is often close.
    A rule vote calls every day certainly one thing."""
    model = hmm.fit_best(regime_series)
    current = model.current()

    assert 0.0 <= current["confidence"] <= 1.0
    assert sum(current["distribution"].values()) == pytest.approx(1.0, abs=0.01)


def test_it_captures_persistence(regime_series):
    """The property a memoryless vote discards: regimes last."""
    model = hmm.fit_best(regime_series)

    for state, probability in model.persistence().items():
        assert probability > 0.5, f"{state} has no persistence at all"
    assert all(days > 1 for days in model.expected_duration().values())


def test_a_state_holding_a_handful_of_days_is_not_called_a_regime():
    """A three-state fit on a two-regime market puts the fattest 2% of days in
    a bucket. Reporting that as a regime would have the desk switching posture
    on a handful of sessions."""
    rng = np.random.default_rng(11)
    two_regimes = pd.Series(np.concatenate([
        rng.normal(0.001, 0.007, 500), rng.normal(-0.002, 0.03, 300),
    ]))

    three = hmm.fit(two_regimes, states=3)
    if not three.usable:
        # Whatever went wrong, it must say what. `usable=False` with no reason
        # leaves the caller guessing.
        assert three.degenerate
        assert any(
            phrase in three.degenerate
            for phrase in ("outliers", "indistinguishable", "converge", "observations")
        ), three.degenerate


def test_it_steps_down_to_the_states_the_data_supports(regime_series):
    model = hmm.fit_best(regime_series, max_states=3)

    assert model.usable
    if model.states < 3:
        assert model.attempted, "it should record why the richer fit was rejected"


def test_too_little_history_is_refused_with_a_reason():
    short = pd.Series(np.random.default_rng(0).normal(0, 0.01, 50))
    model = hmm.fit(short)

    assert not model.usable
    assert "observations" in model.degenerate


def test_the_output_admits_the_labels_are_an_interpretation(regime_series):
    """Nobody labelled these days. Calling one state "risk-off" is a judgement
    applied afterwards by sorting on mean return."""
    blob = hmm.fit_best(regime_series).to_dict()
    assert "unsupervised" in blob["note"]


def test_the_states_are_ordered_by_mean_return(regime_series):
    model = hmm.fit_best(regime_series)
    if "risk_off" in model.labels and "risk_on" in model.labels:
        assert model.means[model.labels.index("risk_off")] < model.means[
            model.labels.index("risk_on")
        ]


# ===========================================================================
# Regime-conditional factor weights
# ===========================================================================


BASE = {"momentum": 0.35, "quality": 0.15, "value": 0.15, "low_vol": 0.15, "growth": 0.20}


def test_risk_off_tilts_away_from_momentum():
    tilted = hmm.regime_weights(BASE, {"risk_off": 1.0})

    assert tilted["momentum"] < BASE["momentum"]
    assert tilted["low_vol"] > BASE["low_vol"]
    assert tilted["quality"] > BASE["quality"]


def test_risk_on_tilts_toward_momentum():
    tilted = hmm.regime_weights(BASE, {"risk_on": 1.0})
    assert tilted["momentum"] > BASE["momentum"]


def test_the_total_weight_is_unchanged():
    """A tilt changes the balance between factors, never the overall exposure
    to them."""
    for distribution in ({"risk_off": 1.0}, {"risk_on": 1.0}, {"neutral": 1.0}):
        tilted = hmm.regime_weights(BASE, distribution)
        assert sum(tilted.values()) == pytest.approx(sum(BASE.values()), abs=1e-3)


def test_a_marginal_call_moves_the_weights_only_a_little():
    """Switching hard on a 55/45 classification is how a portfolio churns
    itself to death at every wobble."""
    marginal = hmm.regime_weights(BASE, {"risk_off": 0.55, "risk_on": 0.45})
    certain = hmm.regime_weights(BASE, {"risk_off": 1.0})

    assert abs(marginal["momentum"] - BASE["momentum"]) < abs(
        certain["momentum"] - BASE["momentum"]
    )


def test_a_neutral_regime_leaves_the_weights_alone():
    tilted = hmm.regime_weights(BASE, {"neutral": 1.0})
    for factor, weight in BASE.items():
        assert tilted[factor] == pytest.approx(weight, abs=1e-3)


def test_an_unknown_state_falls_back_to_neutral():
    tilted = hmm.regime_weights(BASE, {"tuesday": 1.0})
    assert tilted["momentum"] == pytest.approx(BASE["momentum"], abs=1e-3)


# ===========================================================================
# Black-Litterman
# ===========================================================================


@pytest.fixture
def market():
    rng = np.random.default_rng(5)
    index = rng.normal(0.0004, 0.010, 400)
    returns = pd.DataFrame({
        name: index * beta + rng.normal(0, 0.008, 400)
        for name, beta in zip("ABCD", (0.8, 1.0, 1.3, 0.6))
    })
    return returns.cov(), pd.Series(0.25, index=list("ABCD"))


def test_with_no_views_the_prior_stands(market):
    covariance, weights = market
    result = vw.black_litterman(covariance, weights)

    assert result.views_applied == 0
    np.testing.assert_allclose(result.expected_returns, result.prior)


def test_a_confident_view_moves_the_estimate(market):
    covariance, weights = market
    result = vw.black_litterman(covariance, weights, {"A": 0.05}, {"A": 0.9})

    assert result.views_applied == 1
    assert result.shifted["A"] > 0.01


def test_a_weak_view_barely_moves_it(market):
    """This is the entire point of the method: the shift is proportional to
    the strength of the view, not to its existence."""
    covariance, weights = market
    strong = vw.black_litterman(covariance, weights, {"A": 0.05}, {"A": 0.9})
    weak = vw.black_litterman(covariance, weights, {"A": 0.05}, {"A": 0.05})

    assert weak.shifted["A"] < strong.shifted["A"] / 5


def test_a_view_with_no_confidence_is_ignored_entirely(market):
    """The honest handling of "we have no opinion" - not half-applying it."""
    covariance, weights = market
    result = vw.black_litterman(covariance, weights, {"A": 0.05}, {"A": 0.0})

    assert result.views_applied == 0
    np.testing.assert_allclose(result.expected_returns, result.prior)


def test_a_view_on_one_asset_moves_its_correlated_neighbours(market):
    """The covariance is doing work: a view on A is information about anything
    A moves with."""
    covariance, weights = market
    result = vw.black_litterman(covariance, weights, {"A": 0.05}, {"A": 0.9})

    assert result.shifted["C"] != 0.0


def test_the_prior_comes_from_the_weights_not_from_realised_means(market):
    """Realised means on 60 observations are noise; feeding them to an
    optimiser produces enormous confident bets on whatever drifted up."""
    covariance, weights = market
    prior = vw.implied_equilibrium_returns(covariance, weights)

    assert len(prior) == len(weights)
    assert (prior > 0).all(), "positive weights on positive-variance assets"


def test_a_neutral_conviction_produces_no_view():
    """Conviction 50 is no opinion and must not tilt the book."""
    assert vw.conviction_to_view(50.0, 0.1) == (0.0, 0.0)


def test_dispersion_reduces_confidence():
    """Five analysts disagreeing at an average of 70 is weaker than five
    agreeing at 70."""
    _, agreed = vw.conviction_to_view(85.0, dispersion=0.1)
    _, split = vw.conviction_to_view(85.0, dispersion=0.9)

    assert agreed > split


def test_a_bearish_conviction_produces_a_negative_view():
    view, confidence = vw.conviction_to_view(20.0, 0.1)
    assert view < 0 and confidence > 0


def test_no_common_assets_is_handled():
    result = vw.black_litterman(pd.DataFrame(), pd.Series({"A": 1.0}))
    assert result.views_applied == 0
    assert "no assets in common" in result.note


# ===========================================================================
# Kalman beta and IVOL
# ===========================================================================


@pytest.fixture
def beta_step():
    rng = np.random.default_rng(5)
    index = rng.normal(0.0004, 0.010, 400)
    stock = np.concatenate([
        index[:200] * 0.6 + rng.normal(0, 0.005, 200),
        index[200:] * 1.6 + rng.normal(0, 0.005, 200),
    ])
    return pd.Series(stock), pd.Series(index)


def test_beta_tracks_a_change(beta_step):
    stock, index = beta_step
    path = vw.kalman_beta(stock, index)

    assert path is not None
    assert path.beta.iloc[150] < 1.0 < path.latest_beta


def test_a_stable_beta_is_estimated_correctly():
    rng = np.random.default_rng(5)
    index = pd.Series(rng.normal(0.0004, 0.010, 400))
    stock = pd.Series(index.to_numpy() * 1.0 + rng.normal(0, 0.005, 400))

    path = vw.kalman_beta(stock, index)
    assert path.latest_beta == pytest.approx(1.0, abs=0.15)


def test_an_estimate_exists_from_the_first_observation(beta_step):
    """A 60-day rolling beta is undefined for its first sixty observations."""
    stock, index = beta_step
    assert vw.kalman_beta(stock, index).beta.notna().all()


def test_stability_is_lower_when_beta_actually_moved(beta_step):
    stock, index = beta_step
    rng = np.random.default_rng(5)
    calm = pd.Series(index.to_numpy() * 1.0 + rng.normal(0, 0.005, 400))

    assert vw.kalman_beta(stock, index).stability < vw.kalman_beta(calm, index).stability


def test_the_observation_variance_is_residual_not_total(beta_step):
    """Using total variance tells the filter every observation is as noisy as
    the stock's whole move, so beta crawls: it reached 1.13 on a genuine
    0.6 -> 1.6 step where the residual version reaches 1.36."""
    stock, index = beta_step

    residual = vw.kalman_beta(stock, index).latest_beta
    total = vw.kalman_beta(
        stock, index, observation_variance=float(np.var(stock)),
    ).latest_beta

    assert residual > total


def test_too_little_history_yields_nothing():
    short = pd.Series(np.random.default_rng(0).normal(size=20))
    assert vw.kalman_beta(short, short) is None


def test_idiosyncratic_volatility_excludes_the_market():
    """A high-beta stock in a volatile market can have very little
    idiosyncratic risk, and it is the idiosyncratic part that diversifies."""
    rng = np.random.default_rng(9)
    index = pd.Series(rng.normal(0, 0.02, 300))
    pure_beta = pd.Series(index.to_numpy() * 2.0)
    noisy = pd.Series(index.to_numpy() * 0.5 + rng.normal(0, 0.02, 300))

    assert vw.idiosyncratic_volatility(pure_beta, index) < vw.idiosyncratic_volatility(
        noisy, index
    )


def test_ivol_needs_a_moving_market():
    flat = pd.Series([0.0] * 200)
    assert vw.idiosyncratic_volatility(pd.Series([0.01] * 200), flat) is None

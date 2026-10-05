"""Signal measures (ALGORITHMS.md P1 #16/#18/#19/#20, P2 #27/#28).

Two of these shipped badly calibrated on the first attempt and the tests are
written to keep them honest: the textbook Hurst bands labelled 53% of pure
random walks as trending or mean-reverting, and the textbook CUSUM parameters
raised a false alarm on 59% of them. A coin flip presented as a signal is worse
than no signal, because someone acts on it.

So the null tests below are the important ones: run the estimator on data with
nothing in it and require that it says so.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import signals as sg


def _random_walk(n: int = 400, seed: int = 0, drift: float = 0.0, vol: float = 0.01):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))))


def _mean_reverting(n: int = 400, seed: int = 3, speed: float = 0.25):
    rng = np.random.default_rng(seed)
    values = [100.0]
    for _ in range(n - 1):
        values.append(values[-1] + speed * (100 - values[-1]) + rng.normal(0, 1.0))
    return pd.Series(values)


# ===========================================================================
# Amihud illiquidity
# ===========================================================================


def test_an_illiquid_stock_scores_far_higher():
    """Turnover says how much changed hands; this says how far the price moved
    to make that happen. It is the second number that decides whether you can
    actually get out."""
    prices = _random_walk()
    rng = np.random.default_rng(1)

    liquid = sg.amihud_illiquidity(prices, pd.Series(rng.uniform(5e6, 1e7, len(prices))))
    illiquid = sg.amihud_illiquidity(prices, pd.Series(rng.uniform(1e3, 5e3, len(prices))))

    assert illiquid > liquid * 100


def test_too_little_history_is_none_not_zero():
    """0.0 reads as "perfectly liquid", which is the opposite of "unknown"."""
    assert sg.amihud_illiquidity(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0])) is None


def test_zero_volume_days_are_excluded_rather_than_dividing_by_zero():
    prices = _random_walk(100)
    volume = pd.Series([0.0] * 50 + [1e6] * 50)

    value = sg.amihud_illiquidity(prices, volume)
    assert value is not None and math.isfinite(value)


def test_the_percentile_is_what_is_interpretable():
    """The raw number is not comparable across price levels; "most illiquid
    decile of today's universe" is."""
    ranked = sg.illiquidity_percentile({"A": 0.001, "B": 0.1, "C": 10.0, "D": None})

    assert ranked["C"] > ranked["B"] > ranked["A"]
    assert ranked["D"] == 0.5, "an unmeasurable name should sit in the middle"


# ===========================================================================
# Hurst — and its null
# ===========================================================================


def test_a_mean_reverting_series_is_identified():
    series = _mean_reverting()
    hurst = sg.hurst_exponent(series)

    assert hurst is not None and hurst < 0.4
    assert sg.trend_character(hurst, len(series)) == "mean_reverting"


def test_pure_noise_is_rarely_given_a_character():
    """The calibration that matters. The textbook 0.45/0.55 bands sit inside
    the estimator's own noise and label 53% of random walks."""
    labels = [
        sg.trend_character(sg.hurst_exponent(_random_walk(400, seed=i)), 400)
        for i in range(120)
    ]
    false_signals = sum(1 for label in labels if label != "random_walk")

    assert false_signals / len(labels) < 0.15, (
        f"{false_signals}/{len(labels)} random walks were given a character"
    )


@pytest.mark.parametrize("n", [100, 200, 400])
def test_a_random_walk_is_rarely_called_mean_reverting_at_any_length(n):
    """The null for the label the evidence packs and position health read. The band was centred on
    0.5 while the estimator averages 0.33-0.47 on random walks, so 8.5% of 400-bar walks (29% at
    100) were called mean-reverting and a contrarian reading was handed noise. Each side must now
    fire near its nominal 2.5%: 2000 walks, bound at 2.5% + 3 binomial standard errors (3.5%)."""
    walks = 2000
    rng = np.random.default_rng(20261005 + n)
    labels = [sg.trend_character(sg.hurst_exponent(pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, n))))), n) for _ in range(walks)]
    bound = 0.025 + 3 * (0.025 * 0.975 / walks) ** 0.5
    assert labels.count("mean_reverting") / walks <= bound, labels.count("mean_reverting")
    assert labels.count("trending") / walks <= bound, labels.count("trending")


def test_the_band_narrows_as_the_series_lengthens():
    """A fixed band is wrong at every length: too tight on short series, and
    needlessly loose on long ones."""
    assert sg.hurst_band(200) > sg.hurst_band(400) > sg.hurst_band(1600)


def test_the_band_scales_as_one_over_root_n():
    assert sg.hurst_band(1600) == pytest.approx(sg.hurst_band(400) / 2, rel=0.01)


def test_an_unknown_length_uses_the_wider_band():
    """Claiming less is the safe direction to be wrong in."""
    borderline = 0.5 + sg.hurst_band(400) + 0.001

    assert sg.trend_character(borderline, 400) == "trending"
    assert sg.trend_character(borderline, None) == "random_walk"


def test_too_short_a_series_yields_no_estimate():
    assert sg.hurst_exponent(pd.Series(np.arange(10, dtype=float))) is None


def test_no_estimate_is_reported_as_unknown():
    assert sg.trend_character(None) == "unknown"


# ===========================================================================
# Mean-reversion half-life
# ===========================================================================


def test_a_faster_process_has_a_shorter_half_life():
    """Half-lives of three days and ninety days are opposite trades on the same
    signal, so this is what decides the holding period."""
    fast = sg.mean_reversion_half_life(_mean_reverting(speed=0.5, seed=11))
    slow = sg.mean_reversion_half_life(_mean_reverting(speed=0.05, seed=11))

    assert fast is not None and slow is not None
    assert fast < slow


def test_a_trending_series_has_no_half_life():
    """None is the honest answer; an enormous number would be read as a real
    estimate."""
    strong_trend = pd.Series(np.arange(1, 401, dtype=float))
    assert sg.mean_reversion_half_life(strong_trend) is None


def test_a_flat_series_yields_nothing():
    assert sg.mean_reversion_half_life(pd.Series([100.0] * 100)) is None


def test_too_little_history_yields_nothing():
    assert sg.mean_reversion_half_life(pd.Series([1.0, 2.0, 3.0])) is None


# ===========================================================================
# CUSUM — and its null
# ===========================================================================


def test_a_real_break_is_detected():
    rng = np.random.default_rng(3)
    calm = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, 200)))
    crash = calm[-1] * np.exp(np.cumsum(rng.normal(-0.02, 0.04, 200)))
    series = pd.Series(np.concatenate([calm, crash]))

    result = sg.cusum_break(series)

    assert result["detected"] is True
    assert result["direction"] == "downward"


def test_a_calm_series_rarely_raises_an_alarm():
    """The textbook h=5, k=0.5 pair is tuned for continuous monitoring where a
    periodic false alarm is acceptable. Asked "did this 400-bar series break",
    it answers yes 59% of the time on pure noise."""
    alarms = sum(
        1 for i in range(120) if sg.cusum_break(_random_walk(400, seed=i))["detected"]
    )

    assert alarms / 120 < 0.10, f"{alarms}/120 false alarms"


def test_the_threshold_rises_with_the_length_of_the_series():
    """A longer series accumulates more, so a fixed threshold trips on length
    alone rather than on any change."""
    assert sg.cusum_threshold(1000) > sg.cusum_threshold(200)


def test_a_flat_series_reports_no_variation():
    result = sg.cusum_break(pd.Series([100.0] * 100))
    assert result["detected"] is False
    assert "no variation" in result["reason"]


def test_too_little_history_is_reported_as_such():
    result = sg.cusum_break(pd.Series([1.0, 2.0, 3.0]))
    assert result["detected"] is False
    assert "not enough history" in result["reason"]


# ===========================================================================
# Factor momentum
# ===========================================================================


def test_a_steadily_rising_factor_scores_higher_than_a_spiky_one():
    """A factor drifting up steadily is a stronger statement than one that
    spiked once, and a plain mean cannot tell them apart."""
    rng = np.random.default_rng(0)
    steady = pd.Series(0.5 + rng.normal(0, 0.05, 20))          # drifts up quietly
    spiky = pd.Series(rng.normal(0, 2.0, 20))                  # same mean, all noise
    spiky.iloc[10] = 12.0
    panel = pd.DataFrame({"steady": steady, "spiky": spiky})

    scores = sg.factor_momentum(panel, lookback=12, skip=1)

    assert scores["steady"] > scores["spiky"]


def test_a_perfectly_steady_factor_is_maximal_not_zero():
    """Zero variance with a non-zero mean is the strongest possible drift.
    Reporting 0.0 would call a perfectly steady factor momentum-less."""
    panel = pd.DataFrame({"up": [0.5] * 20, "down": [-0.5] * 20, "flat": [0.0] * 20})

    scores = sg.factor_momentum(panel, lookback=12, skip=1)

    assert scores["up"] == sg.FACTOR_MOMENTUM_CAP
    assert scores["down"] == -sg.FACTOR_MOMENTUM_CAP
    assert scores["flat"] == 0.0


def test_the_score_is_capped():
    """An information ratio from twelve observations is unstable at the
    extremes; uncapped, one quiet stretch dominates the comparison."""
    panel = pd.DataFrame({"f": [1.0] * 19 + [1.0000001]})

    assert abs(sg.factor_momentum(panel, lookback=12, skip=1)["f"]) <= sg.FACTOR_MOMENTUM_CAP


def test_the_most_recent_period_is_skipped():
    """The last month is dominated by short-term reversal, which is a different
    effect pointing the other way."""
    panel = pd.DataFrame({"f": [1.0] * 15 + [-99.0]})

    with_skip = sg.factor_momentum(panel, lookback=12, skip=1)
    without = sg.factor_momentum(panel, lookback=12, skip=0)

    assert with_skip["f"] > without["f"]


def test_too_little_history_returns_nothing():
    assert sg.factor_momentum(pd.DataFrame({"f": [1.0, 2.0]})) == {}


def test_an_empty_panel_is_handled():
    assert sg.factor_momentum(pd.DataFrame()) == {}


# ===========================================================================
# Sector-relative strength
# ===========================================================================


def test_a_stock_is_measured_against_its_own_sector():
    """Comparing everything to the index means an ordinary bank in a soaring
    banking sector reads as strong."""
    returns = {"A": 10.0, "B": 12.0, "C": 11.0, "D": 2.0, "E": 3.0, "F": 1.0}
    sectors = {"A": "BANK", "B": "BANK", "C": "BANK", "D": "IT", "E": "IT", "F": "IT"}

    relative = sg.sector_relative_strength(returns, sectors)

    # B is the best bank; E the best IT name - despite E's raw return being far
    # lower than every bank.
    assert relative["B"] > 0 and relative["E"] > 0
    assert relative["A"] < 0 and relative["F"] < 0


def test_the_median_is_used_so_one_outlier_cannot_redefine_the_peer_group():
    returns = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 500.0}
    sectors = dict.fromkeys(returns, "IT")

    relative = sg.sector_relative_strength(returns, sectors)

    # With a mean the whole sector would read as deeply negative.
    assert relative["B"] < 0 < relative["C"]
    assert relative["D"] > 0


def test_a_sector_too_small_to_compare_scores_zero():
    """Two names do not make a peer group, and pretending otherwise
    manufactures a signal out of one comparison."""
    returns = {"A": 10.0, "B": -10.0}
    sectors = {"A": "TINY", "B": "TINY"}

    assert sg.sector_relative_strength(returns, sectors) == {"A": 0.0, "B": 0.0}


# ===========================================================================
# the combined view
# ===========================================================================


def test_describe_returns_every_measure():
    prices = _random_walk(400)
    volume = pd.Series(np.random.default_rng(0).uniform(1e6, 5e6, 400))

    described = sg.describe(prices, volume)

    assert set(described) >= {"hurst", "character", "half_life_days", "amihud", "break"}
    assert described["character"] in (
        "trending", "mean_reverting", "random_walk", "unknown"
    )


def test_describe_states_the_band_it_judged_against():
    """The threshold is part of the claim, not a hidden constant."""
    assert "hurst_band" in sg.describe(_random_walk(400))


def test_describe_works_without_volume():
    described = sg.describe(_random_walk(400))
    assert described["amihud"] is None

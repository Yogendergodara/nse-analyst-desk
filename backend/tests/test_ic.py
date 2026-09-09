"""The Information Coefficient (ALGORITHMS.md, IC framework).

This is the module that judges every other one, so it is tested against known
answers rather than against itself: closed-form distribution values, panels
built with a signal deliberately planted in them, and panels built from pure
noise that it must refuse to endorse.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import ic


def _panel(rng, periods=60, symbols=80, prefix="S"):
    return pd.DataFrame(
        rng.normal(size=(periods, symbols)),
        index=pd.date_range("2024-01-01", periods=periods, freq="ME"),
        columns=[f"{prefix}{i}" for i in range(symbols)],
    )


# ===========================================================================
# distributions
# ===========================================================================


def test_the_normal_cdf_matches_known_values():
    assert ic.normal_cdf(0.0) == pytest.approx(0.5)
    assert ic.normal_cdf(1.96) == pytest.approx(0.975, abs=1e-3)
    assert ic.normal_cdf(-1.96) == pytest.approx(0.025, abs=1e-3)


def test_the_t_distribution_matches_a_published_critical_value():
    """t(20) two-sided 5% is 2.086. Getting this wrong would misjudge every
    factor by shifting the significance threshold."""
    assert ic.t_two_sided_p(2.086, df=20) == pytest.approx(0.05, abs=1e-3)
    assert ic.t_two_sided_p(2.228, df=10) == pytest.approx(0.05, abs=1e-3)
    assert ic.t_two_sided_p(0.0, df=10) == pytest.approx(1.0)


def test_the_t_distribution_converges_to_the_normal():
    assert ic.t_two_sided_p(1.96, df=1_000_000) == pytest.approx(0.05, abs=1e-3)


def test_the_t_distribution_is_fatter_tailed_than_the_normal_at_small_df():
    """The reason not to use a normal approximation: at the sample sizes an
    honest backtest of this system actually has, it is meaningfully wrong."""
    assert ic.t_two_sided_p(1.96, df=8) > ic.t_two_sided_p(1.96, df=10_000)


def test_a_degenerate_t_call_does_not_raise():
    assert ic.t_two_sided_p(float("nan"), df=10) == 1.0
    assert ic.t_two_sided_p(2.0, df=0) == 1.0


# ===========================================================================
# multiple testing
# ===========================================================================


def test_pure_noise_yields_no_discoveries():
    assert ic.benjamini_hochberg([0.9, 0.7, 0.5, 0.44, 0.3]) == [False] * 5


def test_a_genuinely_small_p_value_survives():
    assert ic.benjamini_hochberg([0.0001, 0.7, 0.5, 0.44, 0.3])[0] is True


def test_a_borderline_p_value_is_rejected_when_many_were_tested():
    """p = 0.04 is "significant" alone. Tested alongside nineteen others it is
    the result you would expect from noise."""
    p_values = [0.04] + [0.5] * 19
    assert ic.benjamini_hochberg(p_values, fdr=0.10)[0] is False


def test_the_procedure_is_monotone():
    """If a p-value passes, everything smaller must pass too - the classic
    off-by-one in a BH implementation breaks exactly this."""
    p_values = [0.001, 0.008, 0.02, 0.04, 0.2, 0.6]
    passed = ic.benjamini_hochberg(p_values, fdr=0.10)
    assert passed == sorted(passed, reverse=True)


def test_an_empty_test_set_is_not_an_error():
    assert ic.benjamini_hochberg([]) == []


# ===========================================================================
# one period
# ===========================================================================


def test_a_perfectly_ordered_factor_scores_one():
    x = np.arange(20, dtype=float)
    assert ic.information_coefficient(x, x) == pytest.approx(1.0)


def test_a_perfectly_inverted_factor_scores_minus_one():
    """The sign matters: an IC of -0.05 is a signal to be used backwards, not
    an absence of signal."""
    x = np.arange(20, dtype=float)
    assert ic.information_coefficient(x, -x) == pytest.approx(-1.0)


def test_rank_ic_ignores_the_size_of_the_outlier():
    """One stock that quadruples can carry an entire Pearson correlation.
    Spearman measures what the strategy does, which is order names."""
    factor = np.arange(30, dtype=float)
    returns = np.arange(30, dtype=float)
    returns[-1] = 10_000.0

    assert ic.information_coefficient(factor, returns, "rank") == pytest.approx(1.0)


def test_pearson_is_available_when_the_magnitudes_are_the_point():
    factor = np.arange(30, dtype=float)
    assert ic.information_coefficient(factor, factor, "pearson") == pytest.approx(1.0)


def test_too_few_names_returns_nan_not_zero():
    """0.0 reads as "measured, and found no signal". nan says "did not
    measure", which is a different claim."""
    assert math.isnan(ic.information_coefficient([1, 2, 3], [1, 2, 3]))


def test_a_constant_factor_has_no_ordering_to_test():
    assert math.isnan(ic.information_coefficient([5.0] * 20, list(range(20))))


def test_missing_values_are_dropped_pairwise():
    factor = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0]
    returns = [1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0]
    assert ic.information_coefficient(factor, returns) == pytest.approx(1.0)


def test_mismatched_lengths_are_rejected_loudly():
    with pytest.raises(ValueError):
        ic.information_coefficient([1, 2, 3], [1, 2])


def test_ties_do_not_manufacture_an_ordering():
    """Half the universe on the same factor value is common - every stock with
    no analyst coverage, say. Ranking them arbitrarily invents signal."""
    factor = [1.0] * 10 + [2.0] * 10
    returns = list(range(20))
    value = ic.information_coefficient(factor, returns)
    assert 0.7 < value < 0.95, f"tie handling looks wrong: {value}"


# ===========================================================================
# across periods
# ===========================================================================


def test_a_planted_signal_is_found():
    rng = np.random.default_rng(11)
    signal = _panel(rng)
    forward = pd.DataFrame(
        0.04 * signal.values + rng.normal(scale=0.30, size=signal.shape),
        index=signal.index, columns=signal.columns,
    )

    report = ic.evaluate_factor(signal, forward, "planted")

    assert report.mean_ic > 0.05
    assert report.p_value < 0.01
    assert report.strength in ("decent", "strong")
    assert "predictive" in report.verdict


def test_pure_noise_is_not_endorsed():
    rng = np.random.default_rng(3)
    factor, forward = _panel(rng), _panel(rng)

    report = ic.evaluate_factor(factor, forward, "noise")

    assert abs(report.mean_ic) < 0.05
    assert report.p_value > 0.05


def test_testing_many_factors_does_not_manufacture_a_winner():
    """The headline failure mode. Twelve independent noise factors, and the
    best of them will look significant at p < 0.05 about half the time."""
    rng = np.random.default_rng(5)
    forward = _panel(rng)
    panels = {f"noise_{i}": _panel(rng, prefix=f"N{i}_") for i in range(12)}
    for panel in panels.values():
        panel.columns = forward.columns

    reports = ic.evaluate_factors(panels, forward)

    assert not any(r.survives_fdr for r in reports.values()), (
        "a factor built from noise was reported as a discovery"
    )


def test_a_real_factor_still_survives_the_correction():
    """The correction must not be so blunt that it rejects everything."""
    rng = np.random.default_rng(7)
    real = _panel(rng)
    forward = pd.DataFrame(
        0.05 * real.values + rng.normal(scale=0.25, size=real.shape),
        index=real.index, columns=real.columns,
    )
    panels = {"real": real}
    for i in range(8):
        noise = _panel(rng, prefix=f"N{i}_")
        noise.columns = forward.columns
        panels[f"noise_{i}"] = noise

    reports = ic.evaluate_factors(panels, forward)

    assert reports["real"].survives_fdr is True
    assert sum(bool(r.survives_fdr) for r in reports.values()) == 1


def test_the_t_statistic_counts_periods_not_stocks():
    """Five hundred stocks in one month is one observation of the factor, not
    five hundred. Treating breadth as sample size is the single most common way
    a dead factor is reported as significant.

    Tested on the IC series directly: given identical per-period ICs, the
    t-statistic must depend on how many periods there were and on nothing else.
    Breadth legitimately makes each period's IC more precise, so measuring this
    through a simulation would confound the two effects.
    """
    values = [0.03, 0.05, -0.01, 0.04, 0.02, 0.06, 0.01, 0.03, 0.05, -0.02,
              0.04, 0.03, 0.02, 0.05, 0.01, 0.04]

    thin = ic.summarise_ic(values, "f", breadth=[20] * len(values))
    broad = ic.summarise_ic(values, "f", breadth=[4000] * len(values))

    assert thin.t_stat == pytest.approx(broad.t_stat), (
        "breadth leaked into the significance test"
    )
    assert thin.mean_breadth == 20 and broad.mean_breadth == 4000

    # And it does grow with periods: the same mean and spread, twice as long.
    longer = ic.summarise_ic(values * 4, "f")
    assert abs(longer.t_stat) > abs(thin.t_stat)
    assert longer.icir == pytest.approx(thin.icir, rel=0.05), (
        "ICIR is a per-period ratio and must not grow with sample length"
    )


def test_too_few_periods_is_reported_as_not_measurable():
    rng = np.random.default_rng(2)
    factor = _panel(rng, periods=5)
    forward = _panel(rng, periods=5)
    forward.columns = factor.columns

    report = ic.evaluate_factor(factor, forward, "thin")

    assert not report.interpretable
    assert report.strength == "not measurable yet"
    assert "not yet evidence" in report.verdict
    assert report.survives_fdr is None


def test_an_empty_panel_produces_an_empty_report_not_a_crash():
    empty = pd.DataFrame()
    report = ic.evaluate_factor(empty, empty, "nothing")

    assert report.n_periods == 0
    assert report.p_value == 1.0
    assert not report.interpretable


def test_the_icir_uses_the_sample_standard_deviation():
    """With ddof=0 the ICIR is inflated, and most so at the small sample sizes
    where it is already least trustworthy."""
    values = [0.02, 0.04, -0.01, 0.03, 0.05]
    report = ic.summarise_ic(values, "f")

    expected_std = float(pd.Series(values).std(ddof=1))
    assert report.ic_std == pytest.approx(expected_std)
    assert report.icir == pytest.approx(float(np.mean(values)) / expected_std)


def test_the_report_serialises():
    rng = np.random.default_rng(4)
    factor = _panel(rng)
    forward = _panel(rng)
    forward.columns = factor.columns

    blob = ic.evaluate_factor(factor, forward, "f").to_dict()

    assert set(blob) >= {
        "factor", "mean_ic", "icir", "t_stat", "p_value", "n_periods",
        "interpretable", "strength", "verdict",
    }


# ===========================================================================
# decay, turnover, spread
# ===========================================================================


def test_forward_returns_do_not_look_ahead():
    """Aligning a factor with the return of the period it was computed in
    measures nothing but look-ahead, and reports a spectacular IC."""
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 133.1, 146.41]})

    forward = ic.forward_returns_from_prices(prices, 1)

    assert forward["A"].iloc[0] == pytest.approx(0.10)
    assert math.isnan(forward["A"].iloc[-1]), "the last row cannot know its future"


def test_a_decaying_signal_is_measured_as_decaying():
    rng = np.random.default_rng(21)
    periods, symbols = 90, 60
    index = pd.date_range("2022-01-01", periods=periods, freq="B")
    columns = [f"S{i}" for i in range(symbols)]

    factor = pd.DataFrame(rng.normal(size=(periods, symbols)), index=index, columns=columns)
    # Only the next day's return responds to the factor; later moves are noise.
    daily = pd.DataFrame(rng.normal(scale=0.01, size=(periods, symbols)),
                         index=index, columns=columns)
    daily.iloc[1:] += 0.012 * factor.iloc[:-1].values
    prices = (1 + daily).cumprod() * 100

    decay = ic.ic_decay(factor, prices, horizons=(1, 21))

    assert abs(decay[1].mean_ic) > abs(decay[21].mean_ic), (
        "a one-day signal should not look equally strong at a month"
    )


def test_the_half_life_of_a_signal_that_never_decays_is_nan():
    steady = {
        h: ic.summarise_ic([0.05] * 30, f"h{h}", horizon_days=h) for h in (1, 5, 21)
    }
    assert math.isnan(ic.half_life(steady))


def test_the_half_life_is_found_when_the_signal_does_decay():
    decay = {
        1: ic.summarise_ic([0.08] * 30, "h1", 1),
        5: ic.summarise_ic([0.05] * 30, "h5", 5),
        21: ic.summarise_ic([0.02] * 30, "h21", 21),
    }
    assert ic.half_life(decay) == 21.0


def test_a_stable_factor_has_high_autocorrelation():
    """Low autocorrelation means constant reshuffling, which means turnover,
    which means costs. An IC of 0.04 at 400% turnover is worse than 0.03 that
    barely moves."""
    rng = np.random.default_rng(31)
    base = _panel(rng, periods=40)

    sticky = base.copy()
    for i in range(1, len(sticky)):
        sticky.iloc[i] = 0.95 * sticky.iloc[i - 1] + 0.05 * base.iloc[i]

    assert ic.factor_autocorrelation(sticky) > 0.8
    assert abs(ic.factor_autocorrelation(base)) < 0.3


def test_the_quantile_spread_shows_whether_acting_on_it_pays():
    """A factor can have a respectable IC driven entirely by the middle of the
    distribution, where nobody trades."""
    rng = np.random.default_rng(41)
    factor = _panel(rng)
    forward = pd.DataFrame(
        0.05 * factor.values + rng.normal(scale=0.2, size=factor.shape),
        index=factor.index, columns=factor.columns,
    )

    spread = ic.quantile_spread(factor, forward)

    assert spread["periods"] > 0
    assert spread["mean_spread"] > 0
    assert spread["mean_top"] > spread["mean_bottom"]
    assert spread["hit_rate"] > 0.6


def test_the_spread_of_a_useless_factor_is_flat():
    rng = np.random.default_rng(43)
    factor, forward = _panel(rng), _panel(rng)
    forward.columns = factor.columns

    spread = ic.quantile_spread(factor, forward)

    assert abs(spread["mean_spread"]) < 0.2
    assert abs(spread["t_stat"]) < 2.5


def test_a_universe_too_small_to_bucket_is_skipped_not_guessed():
    rng = np.random.default_rng(47)
    tiny = _panel(rng, periods=20, symbols=4)
    forward = _panel(rng, periods=20, symbols=4)
    forward.columns = tiny.columns

    assert ic.quantile_spread(tiny, forward)["periods"] == 0

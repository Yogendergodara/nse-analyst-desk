"""Accounting forensics (ALGORITHMS.md Phase A).

The screens here answer a question the single `quality` factor could not: a
cheap stock with an F-Score of 2 is cheap for a reason.

Where a published model has fixed constants (Beneish, Altman) the tests check
against those constants rather than against whatever the implementation happens
to produce — a test that only asserts self-consistency would pass just as
happily on transcribed-wrong coefficients.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from alphadesk.algo.forensics import (
    BENEISH_THRESHOLD, M_INTERCEPT, M_WEIGHTS, OTHER_INCOME_FLAG_SHARE, PEAD_WINDOW_DAYS,
    accruals_ratio, altman_z_score, beneish_m_score, earnings_drift_signal, other_income_flag,
    other_income_share, piotroski_f_score, run_forensics, standardised_unexpected_earnings,
)


# A healthy, boring, cash-generative business.
HEALTHY = {
    "net_income": 1200.0, "total_assets": 10000.0, "cash_flow_ops": 1500.0,
    "long_term_debt": 800.0, "current_assets": 4000.0, "current_liabilities": 2000.0,
    "shares_outstanding": 100.0, "gross_profit": 3000.0, "revenue": 8000.0,
    "retained_earnings": 4000.0, "ebit": 1600.0, "total_liabilities": 3000.0,
    "total_equity": 7000.0, "receivables": 900.0, "net_ppe": 3000.0,
    "depreciation": 300.0, "sga": 1000.0, "market_cap": 20000.0,
}

PRIOR = {
    "net_income": 1000.0, "total_assets": 9500.0, "cash_flow_ops": 1250.0,
    "long_term_debt": 1000.0, "current_assets": 3500.0, "current_liabilities": 2000.0,
    "shares_outstanding": 100.0, "gross_profit": 2600.0, "revenue": 7200.0,
    "retained_earnings": 3200.0, "ebit": 1350.0, "total_liabilities": 3200.0,
    "total_equity": 6300.0, "receivables": 800.0, "net_ppe": 2900.0,
    "depreciation": 290.0, "sga": 950.0, "market_cap": 18000.0,
}


# ===========================================================================
# Piotroski F-Score
# ===========================================================================


def test_a_healthy_business_scores_well():
    result = piotroski_f_score(HEALTHY, PRIOR)

    assert result.score >= 7
    assert result.grade in ("solid", "strong")
    assert result.usable
    assert result.missing == []


def test_a_deteriorating_business_scores_badly():
    """The case the single quality factor missed: falling returns, rising debt,
    profit that is not cash, and shares being issued to fund it."""
    failing = {
        **HEALTHY,
        "net_income": -200.0,              # loss
        "cash_flow_ops": -400.0,           # burning cash
        "long_term_debt": 2500.0,          # leverage up
        "current_assets": 2200.0,          # liquidity down
        "shares_outstanding": 130.0,       # dilution
        "gross_profit": 1500.0,            # margin down
        "revenue": 7000.0,                 # turnover down
    }

    result = piotroski_f_score(failing, PRIOR)

    assert result.score <= 2
    assert result.grade == "weak"
    assert result.signals["positive_roa"] is False
    assert result.signals["positive_operating_cash_flow"] is False
    assert result.signals["no_dilution"] is False


def test_all_nine_signals_are_evaluated_when_the_data_is_complete():
    """Nine tests, not eight: a silently dropped signal would shift every score
    by one and no assertion on the total would notice."""
    result = piotroski_f_score(HEALTHY, PRIOR)
    assert len(result.signals) == 9


def test_profit_that_is_not_cash_fails_the_accrual_signal():
    """The classic precursor to a restatement."""
    paper_profit = {**HEALTHY, "net_income": 1400.0, "cash_flow_ops": 200.0}
    result = piotroski_f_score(paper_profit, PRIOR)
    assert result.signals["cash_exceeds_profit"] is False


def test_missing_inputs_are_named_rather_than_scored_as_failures():
    """A blank field is not a failed test. Treating it as one would mark every
    company with a partial filing as distressed."""
    partial = {k: v for k, v in HEALTHY.items() if k not in ("gross_profit", "net_ppe")}

    result = piotroski_f_score(partial, PRIOR)

    assert "gross_profit" in result.missing
    assert "improving_margin" not in result.signals


def test_a_score_built_on_too_little_data_is_marked_unusable():
    """Reporting 3/9 from three inputs alongside a real 3/9 would be a lie of
    presentation: they are not comparable numbers."""
    sparse = {"net_income": 100.0, "total_assets": 1000.0}

    result = piotroski_f_score(sparse, {})

    assert not result.usable
    assert len(result.missing) > 3


# ===========================================================================
# Altman Z-Score
# ===========================================================================


def test_the_emerging_market_variant_is_the_default():
    """The 1968 original was fitted on US manufacturers and systematically
    misclassifies Indian service and asset-light businesses."""
    assert altman_z_score(HEALTHY).variant == "emerging"


def test_the_emerging_variant_uses_its_published_coefficients():
    """Z'' = 3.25 + 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4."""
    result = altman_z_score(HEALTHY, variant="emerging")
    c = result.components

    expected = (
        3.25
        + 6.56 * c["working_capital_ratio"]
        + 3.26 * c["retained_earnings_ratio"]
        + 6.72 * c["ebit_ratio"]
        + 1.05 * c["equity_to_liabilities"]
    )
    # The components are rounded to 4dp for display while z is computed at full
    # precision, so this reconstruction carries ~1e-4 of rounding. Still tight
    # enough to catch a mistyped coefficient, which differ by whole numbers.
    assert result.z == pytest.approx(expected, abs=1e-3)


def test_the_original_variant_uses_its_own_coefficients_and_cutoffs():
    result = altman_z_score(HEALTHY, variant="original")
    c = result.components

    expected = (
        1.2 * c["working_capital_ratio"]
        + 1.4 * c["retained_earnings_ratio"]
        + 3.3 * c["ebit_ratio"]
        + 0.6 * c["market_to_liabilities"]
        + 1.0 * c["asset_turnover"]
    )
    assert result.z == pytest.approx(expected, abs=1e-3)
    assert "asset_turnover" in c, "the original model keeps the sales term"
    assert "asset_turnover" not in altman_z_score(HEALTHY, "emerging").components


def test_the_two_variants_use_different_distress_cutoffs():
    """Applying the original's 1.81 threshold to a Z'' score would call almost
    every healthy Indian company distressed."""
    from alphadesk.algo.forensics import ZScore

    assert ZScore(z=5.0, variant="emerging", components={}).zone == "grey"
    assert ZScore(z=5.0, variant="original", components={}).zone == "safe"
    assert ZScore(z=3.0, variant="emerging", components={}).distressed
    assert not ZScore(z=3.0, variant="original", components={}).distressed


def test_a_solvent_company_is_not_in_the_distress_zone():
    assert not altman_z_score(HEALTHY).distressed


def test_a_company_being_eaten_by_its_liabilities_is_flagged():
    distressed = {
        **HEALTHY,
        "current_assets": 500.0, "current_liabilities": 4000.0,
        "retained_earnings": -3000.0, "ebit": -800.0,
        "total_liabilities": 11000.0, "total_equity": -1000.0,
    }

    result = altman_z_score(distressed)

    assert result.distressed
    assert result.zone == "distress"


def test_missing_inputs_produce_no_score_rather_than_a_confident_zero():
    """A Z of 0.0 sits deep in the distress zone. Returning it for a company
    whose filing simply lacked a field would be a fabricated bankruptcy call."""
    result = altman_z_score({"total_assets": 100.0})

    assert result.missing
    assert result.components == {}


# ===========================================================================
# Beneish M-Score
# ===========================================================================


def test_the_threshold_is_the_published_one():
    assert BENEISH_THRESHOLD == -1.78


def test_the_weights_are_the_published_ones():
    """Transcribed constants are exactly where a silent error hides: every
    score would still look plausible."""
    assert M_INTERCEPT == -4.84
    assert M_WEIGHTS == {
        "dsri": 0.920, "gmi": 0.528, "aqi": 0.404, "sgi": 0.892,
        "depi": 0.115, "sgai": -0.172, "tata": 4.679, "lvgi": -0.327,
    }


def test_a_stable_business_is_not_flagged():
    result = beneish_m_score(HEALTHY, PRIOR)

    assert not result.missing
    assert not result.flagged
    assert result.severity == "normal"
    assert result.m < BENEISH_THRESHOLD


def test_the_manipulation_pattern_is_detected():
    """Receivables and assets growing faster than sales while margins fall and
    accruals rise — earnings manufactured rather than earned."""
    cooked = {
        **HEALTHY,
        "revenue": 16000.0,             # sales doubled
        "receivables": 6000.0,          # but nobody paid
        "gross_profit": 3200.0,         # margin collapsed
        "net_income": 2600.0,
        "cash_flow_ops": 100.0,         # almost none of it is cash
        "total_assets": 22000.0,
        "current_assets": 12000.0,
        "net_ppe": 3100.0,
    }

    result = beneish_m_score(cooked, PRIOR)

    assert result.flagged
    assert result.m > BENEISH_THRESHOLD
    assert result.severity in ("elevated", "high")


def test_the_score_names_which_terms_drove_it():
    """The number alone tells an analyst nothing about where to look."""
    cooked = {
        **HEALTHY, "revenue": 16000.0, "receivables": 6000.0,
        "gross_profit": 3200.0, "net_income": 2600.0, "cash_flow_ops": 100.0,
        "total_assets": 22000.0, "current_assets": 12000.0,
    }

    result = beneish_m_score(cooked, PRIOR)

    assert result.drivers
    assert len(result.drivers) <= 3
    assert all(d in M_WEIGHTS for d in result.drivers)


def test_the_output_says_a_flag_is_not_a_finding_of_fraud():
    """The model has a material false-positive rate. Publishing the number
    without that caveat would be defamatory as well as wrong."""
    note = beneish_m_score(HEALTHY, PRIOR).to_dict()["note"]
    assert "not a finding of fraud" in note


def test_an_incomplete_filing_yields_no_m_score():
    partial = {k: v for k, v in HEALTHY.items() if k != "receivables"}
    assert beneish_m_score(partial, PRIOR).missing


# ===========================================================================
# Sloan accruals
# ===========================================================================


def test_cash_backed_profit_is_good_quality():
    result = accruals_ratio(net_income=1000.0, cash_flow_ops=1400.0, total_assets=10000.0)

    assert result.ratio < 0
    assert not result.poor
    assert result.decile_hint == "good"


def test_profit_that_never_became_cash_is_poor_quality():
    """Two companies with identical earnings are not equivalent if one
    collected the money and the other booked a receivable."""
    result = accruals_ratio(net_income=1000.0, cash_flow_ops=100.0, total_assets=5000.0)

    assert result.ratio == pytest.approx(0.18)
    assert result.poor
    assert result.decile_hint == "very poor"


def test_cash_conversion_is_reported_alongside_the_ratio():
    result = accruals_ratio(1000.0, 800.0, 10000.0)
    assert result.cash_conversion == pytest.approx(0.8)


def test_a_zero_asset_base_does_not_raise():
    """Filing data hits zeroes and nulls constantly; an exception here would
    take down the whole cycle for one bad row."""
    assert accruals_ratio(100.0, 50.0, 0.0).ratio == 0.0


# ===========================================================================
# Post-earnings announcement drift
# ===========================================================================


def test_a_surprise_is_measured_in_its_own_historical_deviations():
    """A ₹2 crore beat means nothing without knowing whether this company
    usually beats by ₹0.1 crore or ₹20 crore."""
    steady = standardised_unexpected_earnings(12.0, 10.0, [0.5, -0.5, 0.4, -0.4])
    erratic = standardised_unexpected_earnings(12.0, 10.0, [8.0, -7.0, 9.0, -6.0])

    assert steady > erratic
    assert steady > 3.0
    assert erratic < 0.5


def test_too_little_history_produces_no_signal_rather_than_a_loud_one():
    """With three prior quarters the standard deviation is noise, and dividing
    by noise manufactures conviction."""
    assert standardised_unexpected_earnings(12.0, 10.0, [1.0, 2.0]) is None


def test_a_company_that_never_surprises_has_no_defined_surprise():
    """Zero deviation means the ratio is undefined, not that the surprise is 0."""
    assert standardised_unexpected_earnings(10.0, 10.0, [0.0, 0.0, 0.0, 0.0]) is None


def test_a_measured_zero_surprise_is_zero_not_none():
    """The null: history with real spread and a result exactly as expected has
    been measured, and the answer is 0.0. None means 'did not measure' - the two
    must not be confused in either direction."""
    assert standardised_unexpected_earnings(10.0, 10.0, [0.5, -0.5, 0.4, -0.4]) == 0.0


def test_a_missing_actual_or_expected_is_not_treated_as_zero():
    """`report.get("actual", 0.0)` in the cycle turned a missing figure into a
    result of 0 against an expectation of 0 - a 'measured' non-surprise."""
    assert standardised_unexpected_earnings(None, 10.0, [0.5, -0.5, 0.4, -0.4]) is None
    assert standardised_unexpected_earnings(12.0, None, [0.5, -0.5, 0.4, -0.4]) is None


def test_an_unassessed_surprise_inside_the_window_is_unassessed_not_no_drift():
    """The headline failure: a stock with no earnings history read as 'no
    post-earnings drift', indistinguishable from one that was measured."""
    today = date(2026, 3, 1)
    unknown = earnings_drift_signal(None, today - timedelta(days=3), now=today)
    measured_flat = earnings_drift_signal(0.1, today - timedelta(days=3), now=today)

    assert unknown.direction == "unassessed" and unknown.strength is None
    assert unknown.sue is None
    assert measured_flat.direction == "none" and measured_flat.strength == 0.0
    assert unknown.to_dict()["sue"] is None          # serialises without raising


def _pack(drift: dict):
    from alphadesk.algo import evidence, risk as riskmod
    from alphadesk.domain.types import IndicatorSet, Regime, ScripStatus

    ind = IndicatorSet(
        symbol="TCS", ts=datetime.now(timezone.utc), close=1000.0, rsi14=58, macd=2.0,
        macd_signal=1.0, macd_hist=1.0, ema20=980, ema50=950, ema200=900, atr14=20,
        adx14=28, bb_upper=1050, bb_lower=950, vwap=1000, volume_ratio_20d=1.8,
        rel_strength=6.0, dist_from_52w_high=-3.0, realised_vol=28.0,
    )
    return evidence.build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30.0),
        status=ScripStatus(symbol="TCS", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT", drift=drift,
    )


def test_the_evidence_pack_omits_an_unmeasured_surprise():
    """An analyst must not be handed 'earnings_surprise_sue +0.00' for a company
    whose surprise was never computed - and the builder must not crash on None."""
    recent = date.today() - timedelta(days=3)

    unknown = _pack(earnings_drift_signal(None, recent).to_dict())
    assert "earnings_surprise_sue" not in {f.metric for f in unknown.facts}

    measured = _pack(earnings_drift_signal(2.5, recent).to_dict())
    assert "earnings_surprise_sue" in {f.metric for f in measured.facts}



def test_drift_is_strongest_immediately_after_results():
    today = date(2025, 6, 30)
    fresh = earnings_drift_signal(2.5, today - timedelta(days=2), now=today)
    stale = earnings_drift_signal(2.5, today - timedelta(days=50), now=today)

    assert fresh.in_drift_window and stale.in_drift_window
    assert fresh.strength > stale.strength
    assert fresh.direction == "positive"


def test_drift_expires_at_the_end_of_the_window():
    today = date(2025, 6, 30)
    expired = earnings_drift_signal(
        3.0, today - timedelta(days=PEAD_WINDOW_DAYS + 5), now=today
    )

    assert not expired.in_drift_window
    assert expired.strength == 0.0
    assert expired.direction == "none"


def test_a_negative_surprise_drifts_downward():
    today = date(2025, 6, 30)
    result = earnings_drift_signal(-2.5, today - timedelta(days=5), now=today)

    assert result.direction == "negative"
    assert result.strength > 0


def test_a_small_surprise_is_not_tradeable():
    today = date(2025, 6, 30)
    assert earnings_drift_signal(0.2, today - timedelta(days=3), now=today).strength == 0.0


def test_no_results_date_means_no_drift_claim():
    assert earnings_drift_signal(3.0, None).direction == "none"


def test_a_datetime_results_date_is_accepted():
    """Callers hand this both dates and timestamps; a TypeError here would
    surface as a mid-cycle crash."""
    now = datetime(2025, 6, 30, 15, 30, tzinfo=timezone.utc)
    result = earnings_drift_signal(2.0, now - timedelta(days=3), now=now)
    assert result.in_drift_window


# ===========================================================================
# Combined report
# ===========================================================================


def test_a_healthy_company_raises_no_red_flags():
    report = run_forensics("HEALTHY", HEALTHY, PRIOR)

    assert report.red_flags == []
    assert report.veto is None
    assert report.quality_adjustment() > 1.0


def test_one_screen_alone_never_vetoes():
    """Every one of these screens has a real false-positive rate. A single-screen
    veto would quietly delete half the smallcap universe."""
    distressed_only = {
        **HEALTHY, "retained_earnings": -4000.0, "ebit": -900.0,
        "total_liabilities": 12000.0, "total_equity": -2000.0,
        "current_assets": 400.0, "current_liabilities": 5000.0,
    }

    report = run_forensics("ONEFLAG", distressed_only, PRIOR)

    assert report.z_score.distressed
    assert report.red_flags, "the flag should still be reported"
    assert report.veto is None, "one screen must not be enough to veto"


def test_two_independent_screens_agreeing_is_a_veto():
    doomed = {
        **HEALTHY,
        "retained_earnings": -4000.0, "ebit": -900.0,
        "total_liabilities": 12000.0, "total_equity": -2000.0,
        "current_assets": 400.0, "current_liabilities": 5000.0,
        "net_income": 3000.0, "cash_flow_ops": -500.0,     # accruals 0.35
    }

    report = run_forensics("DOOMED", doomed, PRIOR)

    assert report.veto
    assert "two independent screens agree" in report.veto


def test_the_quality_adjustment_stays_inside_its_bounds():
    """An unbounded multiplier lets one screen dominate the factor score."""
    for financials in (HEALTHY, {**HEALTHY, "net_income": -500.0, "cash_flow_ops": -900.0}):
        adjustment = run_forensics("X", financials, PRIOR).quality_adjustment()
        assert 0.3 <= adjustment <= 1.3


def test_weak_fundamentals_reduce_the_factor_score():
    weak = {
        **HEALTHY, "net_income": -300.0, "cash_flow_ops": -500.0,
        "long_term_debt": 3000.0, "shares_outstanding": 140.0,
        "gross_profit": 1200.0,
    }

    assert (
        run_forensics("WEAK", weak, PRIOR).quality_adjustment()
        < run_forensics("GOOD", HEALTHY, PRIOR).quality_adjustment()
    )


def test_a_report_with_no_prior_year_still_produces_what_it_can():
    """Newly listed companies have no comparative. That is a reason to skip the
    year-on-year screens, not to skip the company."""
    report = run_forensics("NEW", HEALTHY)

    assert report.f_score is None
    assert report.m_score is None
    assert report.z_score is not None
    assert report.accruals is not None


def test_the_report_serialises_for_the_api():
    blob = run_forensics("HEALTHY", HEALTHY, PRIOR, results_date=date(2025, 6, 1)).to_dict()

    assert blob["symbol"] == "HEALTHY"
    assert set(blob) >= {
        "f_score", "z_score", "m_score", "accruals", "earnings_drift",
        "red_flags", "veto", "quality_adjustment",
    }


def test_an_empty_filing_produces_an_empty_report_not_a_crash():
    report = run_forensics("BLANK", {})

    assert report.red_flags == []
    assert report.veto is None
    assert report.quality_adjustment() == 1.0


# ---------------------------------------------------------------- other income (Yahoo EBIT gap)

# NAUKRI FY2026 as Yahoo files it (rupees): EBIT includes Rs 820 crore of unusual items and
# Rs 273 crore of interest income; operating income does not.
NAUKRI_FY26 = {"ebit": 2.148804e10, "operating_income": 1.065603e10, "revenue": 3.284732e10}


def test_other_income_inflating_ebit_is_flagged_with_its_share():
    """The finding: NAUKRI's EBIT margin read 65% because Yahoo's EBIT carries investment gains;
    its operating margin is 32%. The row must say other income is ~102% of operating profit."""
    assert other_income_share(NAUKRI_FY26) == pytest.approx(1.0165, abs=1e-3)
    flag = other_income_flag(NAUKRI_FY26)
    assert flag is not None and "102% of operating profit" in flag


def test_an_operating_loss_made_positive_by_other_income_is_flagged():
    """Treasury income turning an operating loss into a positive EBIT is the worst case: the
    margin's sign is wrong, not just its size."""
    flag = other_income_flag({"ebit": 5.0e8, "operating_income": -2.0e8})
    assert flag is not None and "operating loss" in flag and "Yahoo" in flag


def test_other_income_that_cannot_be_measured_is_not_a_clean_bill_and_not_a_flag():
    """No operating-income line (the mock, many filings) is 'not measured': no share, no flag,
    never a 0.0 that reads as 'checked, none'."""
    assert other_income_share({"ebit": 1.0e9}) is None and other_income_flag({"ebit": 1.0e9}) is None
    assert other_income_share(None) is None and other_income_flag({}) is None
    assert other_income_share({"ebit": 1.0e9, "operating_income": float("nan")}) is None
    assert other_income_share({"ebit": -1.0e9, "operating_income": -2.0e9}) is None


def test_a_small_or_negative_non_operating_line_is_not_flagged():
    below = {"ebit": 1.0e9 * (1 + OTHER_INCOME_FLAG_SHARE - 0.01), "operating_income": 1.0e9}
    assert other_income_flag(below) is None
    assert other_income_flag({"ebit": 0.8e9, "operating_income": 1.0e9}) is None   # a non-op loss
    at = {"ebit": 1.0e9 * (1 + OTHER_INCOME_FLAG_SHARE), "operating_income": 1.0e9}
    assert other_income_flag(at) is not None

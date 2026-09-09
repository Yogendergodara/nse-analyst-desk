"""Forensics reaching the pipeline (ALGORITHMS.md Phase A, wiring).

`test_forensics.py` proves the screens compute correctly. These prove they
change what the desk publishes — the step that was missing, since `forensics.py`
was complete, had no tests at all, and was imported by nothing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import factors
from alphadesk.domain.types import IndicatorSet
from alphadesk.services import cycle

from tests.test_forensics import HEALTHY, PRIOR


@pytest.fixture
def adapter():
    return get_adapter("mock", 60)


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


def _indicators(symbol: str) -> IndicatorSet:
    return IndicatorSet(
        symbol=symbol, ts=datetime(2025, 6, 2, tzinfo=timezone.utc),
        close=100.0, ema20=99.0, ema50=97.0, ema200=90.0, rsi14=58.0,
        macd=1.2, macd_signal=0.9, macd_hist=0.3, adx14=27.0, atr14=2.1,
        bb_upper=105.0, bb_lower=95.0, vwap=99.5, volume_ratio_20d=1.3,
        rel_strength=4.0, dist_from_52w_high=-6.0, realised_vol=18.0,
    )


# ------------------------------------------------------------------ the feed


def test_the_adapter_supplies_statements_not_just_ratios(adapter):
    """A ratio sheet cannot reconstruct receivables or retained earnings, so
    without this the screens have nothing to run on."""
    blob = adapter.financials("RELIANCE")

    assert blob["current"] and blob["previous"]
    for field in ("receivables", "retained_earnings", "cash_flow_ops", "total_liabilities"):
        assert blob["current"][field] is not None


def test_the_mock_is_reproducible_across_processes(adapter):
    """Python randomises `hash()` for str per interpreter run. Seeding fixture
    data from it made every restart a different dataset — and a failing test
    impossible to reproduce."""
    from alphadesk.domain.constants import stable_hash

    assert stable_hash("RELIANCE") == stable_hash("RELIANCE")
    assert stable_hash("RELIANCE") != stable_hash("TCS")

    # Same seed, second instance: byte-identical, not merely similar.
    again = get_adapter("mock", 60)
    assert adapter.financials("TCS") == again.financials("TCS")
    assert adapter.history("TCS", 400)["close"].iloc[-1] == (
        again.history("TCS", 400)["close"].iloc[-1]
    )


def test_isins_are_stable_because_they_are_identity_keys(adapter):
    """The symbol resolver tracks renames and mergers by ISIN. One that changes
    on restart silently breaks that chain."""
    first = {u["symbol"]: u["isin"] for u in adapter.universe()}
    second = {u["symbol"]: u["isin"] for u in get_adapter("mock", 60).universe()}
    assert first == second


def test_the_problem_companies_are_invented_not_real(adapter):
    """A fabricated insolvency or fraud signal attached to a real listed name is
    defamatory the moment it reaches a screenshot, a log, or a UI."""
    symbols = [u["symbol"] for u in adapter.universe()]

    assert "ZZINSOLV" in symbols and "ZZAGGRES" in symbols
    for entry in adapter.universe():
        if entry["symbol"].startswith("ZZ"):
            assert "synthetic" in entry["name"].lower()


# ------------------------------------------------------------------ screening


def test_the_screen_runs_over_the_whole_universe(adapter):
    symbols = [u["symbol"] for u in adapter.universe()]
    statements = {s: adapter.financials(s) for s in symbols}

    reports = factors.forensic_screen(
        symbols,
        {s: v["current"] for s, v in statements.items()},
        {s: v["previous"] for s, v in statements.items()},
    )

    assert len(reports) == len(symbols)


def test_a_symbol_with_no_statements_is_absent_rather_than_neutral(adapter):
    """Inventing a neutral score would let a company with no filings rank
    alongside one that actually passed."""
    reports = factors.forensic_screen(["NOFILING"], {}, {})
    assert reports == {}


def test_a_malformed_filing_costs_only_that_symbol():
    """One bad row must not cost the universe its screen."""
    reports = factors.forensic_screen(
        ["GOOD", "BROKEN"],
        {"GOOD": HEALTHY, "BROKEN": {"total_assets": object()}},
        {"GOOD": PRIOR},
    )
    assert "GOOD" in reports


def test_the_insolvent_company_is_vetoed(adapter):
    symbols = [u["symbol"] for u in adapter.universe()]
    statements = {s: adapter.financials(s) for s in symbols}
    reports = factors.forensic_screen(
        symbols,
        {s: v["current"] for s, v in statements.items()},
        {s: v["previous"] for s, v in statements.items()},
    )

    vetoes = factors.forensic_vetoes(reports)

    assert "ZZINSOLV" in vetoes
    assert "two independent screens agree" in vetoes["ZZINSOLV"]


def test_one_screen_firing_alone_does_not_veto(adapter):
    """ZZAGGRES trips the Beneish model hard and nothing else. Every one of
    these screens has a real false-positive rate; a single-screen veto would
    quietly delete half the smallcap universe."""
    blob = adapter.financials("ZZAGGRES")
    report = factors.forensic_screen(
        ["ZZAGGRES"], {"ZZAGGRES": blob["current"]}, {"ZZAGGRES": blob["previous"]}
    )["ZZAGGRES"]

    assert report.m_score.severity == "high"
    assert report.red_flags, "the concern should still be visible"
    assert report.veto is None


def test_real_listed_companies_are_not_flagged(adapter):
    """The fixture data must not slander the actual universe."""
    for symbol in ("RELIANCE", "TCS", "INFY", "HDFCBANK"):
        blob = adapter.financials(symbol)
        report = factors.forensic_screen(
            [symbol], {symbol: blob["current"]}, {symbol: blob["previous"]}
        )[symbol]
        assert report.veto is None, f"{symbol} should not be vetoed by fixture data"


# --------------------------------------------------------------- factor effect


def test_bad_books_reduce_the_quality_sleeve():
    """A high ROCE reported by a company manufacturing its earnings is not the
    same signal as one backed by cash."""
    indicators = {"CLEAN": _indicators("CLEAN"), "COOKED": _indicators("COOKED")}
    sectors = {"CLEAN": "IT", "COOKED": "IT"}
    fundamentals = {"CLEAN": {"roce": 25.0}, "COOKED": {"roce": 25.0}}

    cooked = {
        **HEALTHY, "net_income": 3000.0, "cash_flow_ops": -500.0,
        "retained_earnings": -4000.0, "ebit": -900.0,
        "total_liabilities": 12000.0, "total_equity": -2000.0,
        "current_assets": 400.0, "current_liabilities": 5000.0,
    }

    scores = factors.compute(
        indicators, sectors, fundamentals,
        financials={"CLEAN": HEALTHY, "COOKED": cooked},
        prior_financials={"CLEAN": PRIOR, "COOKED": PRIOR},
    )

    assert scores["COOKED"].quality < scores["CLEAN"].quality, (
        "identical reported ROCE, but only one of them is backed by cash"
    )


def test_no_statements_leaves_the_factor_scores_untouched():
    """Absent data must not be read as a penalty."""
    indicators = {"A": _indicators("A"), "B": _indicators("B")}
    sectors = {"A": "IT", "B": "IT"}

    without = factors.compute(indicators, sectors, {})
    with_empty = factors.compute(indicators, sectors, {}, financials={}, prior_financials={})

    assert without["A"].quality == with_empty["A"].quality
    assert without["A"].composite == with_empty["A"].composite


def test_the_adjustment_lands_on_quality_alone():
    """Applying it to the composite would double-count against momentum and
    value, which these screens say nothing about."""
    indicators = {"X": _indicators("X")}
    sectors = {"X": "IT"}
    bad = {**HEALTHY, "net_income": -900.0, "cash_flow_ops": -1400.0}

    plain = factors.compute(indicators, sectors, {})["X"]
    screened = factors.compute(
        indicators, sectors, {}, financials={"X": bad}, prior_financials={"X": PRIOR}
    )["X"]

    assert plain.momentum == screened.momentum
    assert plain.value == screened.value
    assert plain.low_vol == screened.low_vol
    assert plain.growth == screened.growth


# ------------------------------------------------------------------ the cycle


def test_the_cycle_runs_the_screen_and_survives_it(adapter):
    result = asyncio.run(cycle.run_cycle(adapter))
    assert result.picks or result.withheld


def test_a_vetoed_company_is_never_published(adapter):
    """The end of the chain: two screens agree the books are wrong, and the
    stock cannot appear in the Top 10 no matter how good the chart looks."""
    result = asyncio.run(cycle.run_cycle(adapter))

    assert "ZZINSOLV" not in [p.symbol for p in result.picks]

    withheld = {w["symbol"]: w for w in result.withheld}
    if "ZZINSOLV" in withheld:
        assert withheld["ZZINSOLV"]["blocked_by"] == "hard_veto"


def test_an_accounting_veto_outranks_a_strong_chart(adapter):
    """Conviction is a score. A veto is not something a score can outweigh."""
    from alphadesk.algo import publication

    readiness = publication.assess_readiness(
        symbol="ZZINSOLV", completeness=1.0, bars_available=400,
        last_bar_ts=datetime.now(timezone.utc), analyst_coverage=5,
    )
    gate = publication.decide_publication(
        conviction=95.0, readiness=readiness,
        veto_reason="accounting quality: two independent screens agree",
    )

    assert gate.action is publication.Action.AVOID
    assert gate.blocked_by == "hard_veto"
    assert not gate.actionable

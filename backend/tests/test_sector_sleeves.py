"""Sector sleeves: the same sleeve, a different metric per sector (QUERY_ROUTING §5.7.2; H5c, H20).

Some metrics are wrong for a sector, not weak. What can break and would matter: a bank ranked on
debt/equity; a cyclical ranked 'cheap' on peak-earnings P/E; a metric no feed carries silently
replaced by a default; a new sector added to the universe and quietly scored on the wrong sleeves.
"""

from __future__ import annotations

import numpy as np
import pytest

from alphadesk.adapters import universe as universe_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import profiles as P

BANK = "Banking"
CYCLICAL = "Metals"


def test_every_sector_in_the_universe_is_mapped_to_a_group():
    """The PUBLIC_ROUTES pattern: add a sector to the universe without mapping it and this fails,
    instead of the new sector being scored on the default sleeves without anyone deciding that."""
    real = {row[2] for row in universe_module._CORE}
    mock = {row["sector"] for row in get_adapter("mock", 502).universe()}
    assert real == set(universe_module.SECTORS)
    unmapped = sorted((real | mock) - set(P.SECTOR_GROUP))
    assert unmapped == [], f"sectors with no sleeve mapping: {unmapped}"
    assert set(P.SECTOR_GROUP.values()) <= set(P.SECTOR_SLEEVES)


def test_an_unmapped_sector_falls_back_to_the_default_sleeves_and_says_it_is_unmapped():
    assert P.sector_group("Space Mining") is None
    assert P.sleeves_for_sector("Space Mining") is P.DEFAULT_SLEEVES


def test_every_feature_in_every_sleeve_is_registered_and_weights_are_positive():
    for group, spec in P.SECTOR_SLEEVES.items():
        for sleeve, members in spec.items():
            assert sleeve in P.DEFAULT_SLEEVES, (group, sleeve)
            for feature, weight in members.items():
                assert feature in P.FEATURES, f"{group}.{sleeve}: {feature} is not a registered feature"
                assert weight > 0


def test_a_bank_is_never_scored_on_debt_or_roce():
    banned = {"debt_equity", "roce", "gross_profitability", "debt_to_ebitda"}
    used = {f for members in P.SECTOR_SLEEVES["banks"].values() for f in members}
    assert not banned & used

    rng = np.random.default_rng(1)
    raw = {f"B{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(30)}
    sectors = {s: BANK for s in raw}
    score = lambda r: P.score_profile(                                          # noqa: E731
        P.DEFAULT_PROFILE, r, sectors, lambda s: P.sleeves_for_sector(BANK), features=P.FEATURES)
    base = score(raw)
    mangled = {s: {**v, "debt_equity": 1e6 * (i % 3), "roce": -50.0 + i, "gross_profitability": 9.0}
               for i, (s, v) in enumerate(raw.items())}
    assert {s: r.score for s, r in score(mangled).scores.items()} == {s: r.score for s, r in base.scores.items()}


def test_a_cyclical_at_peak_earnings_is_not_ranked_cheap_on_its_pe():
    """P/E is lowest exactly when a commodity cycle peaks. Two metals names identical except one has
    a peak-earnings P/E of 4: they must score the same."""
    assert "pe" not in P.SECTOR_SLEEVES["cyclicals"]["value"]
    rng = np.random.default_rng(2)
    raw = {f"M{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(30)}
    peak = {**raw, "M00": {**raw["M00"], "pe": 4.0}}
    calm = {**raw, "M00": {**raw["M00"], "pe": 40.0}}
    sectors = {s: CYCLICAL for s in raw}
    run = lambda r: P.score_profile(                                            # noqa: E731
        P.DEFAULT_PROFILE, r, sectors, lambda s: P.sleeves_for_sector(CYCLICAL), features=P.FEATURES)
    assert run(peak).scores["M00"].score == run(calm).scores["M00"].score


def test_a_loss_making_platform_is_not_ranked_on_earnings_it_does_not_have():
    """Internet platforms are often loss-making: their P/E is absent or meaningless, ROE and profit
    growth flip sign on a loss. Mangling all three must leave every internet score unchanged, and a
    platform's value must come from price/sales."""
    banned = {"pe", "roe", "profit_growth_yoy", "debt_equity"}
    used = {f for members in P.SECTOR_SLEEVES["internet"].values() for f in members}
    assert not banned & used and "price_to_sales" in P.SECTOR_SLEEVES["internet"]["value"]
    sector = "Internet & Consumer Tech"
    rng = np.random.default_rng(5)
    raw = {f"I{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(30)}
    mangled = {s: {**v, "pe": -900.0 + i, "roe": 1e4 * (i % 2), "profit_growth_yoy": -1e3}
               for i, (s, v) in enumerate(raw.items())}
    run = lambda r: P.score_profile(                                            # noqa: E731
        P.DEFAULT_PROFILE, r, {s: sector for s in r}, lambda s: P.sleeves_for_sector(sector),
        features=P.FEATURES)
    assert {s: x.score for s, x in run(mangled).scores.items()} == {s: x.score for s, x in run(raw).scores.items()}


@pytest.mark.parametrize("sector", [
    "IT", "Internet & Consumer Tech", "Healthcare Services", "Metals", "Power", "Energy"])
def test_a_companys_quality_score_does_not_rise_because_of_interest_or_investment_income(sector):
    """Yahoo's EBIT is pre-tax profit plus interest expense, so it carries treasury income and gains
    on investments: NAUKRI's EBIT margin read 65% against a 32% operating margin. Two filings that
    differ ONLY in Yahoo's EBIT line (other income added; operating income, revenue, profit, cash
    flow and assets identical) must not give the padded one a better quality score in any group
    whose margin measure was switched to operating income."""
    rng = np.random.default_rng(13)
    quality = P.Profile("quality-only", {"quality": 1.0}, source="test")

    def filing(i):
        rev = float(rng.uniform(5e9, 5e10))
        op = rev * float(rng.uniform(0.05, 0.3))
        return {"revenue": rev, "operating_income": op, "ebit": op * 1.05, "net_income": op * 0.7,
                "depreciation": rev * 0.03, "cash_flow_ops": op * 0.8, "total_assets": rev * 1.2,
                "gross_profit": rev * float(rng.uniform(0.3, 0.6)), "long_term_debt": rev * 0.2,
                "receivables": rev * 0.15}

    filings = {f"Q{i:02d}": filing(i) for i in range(20)}
    other_income = filings["Q00"]["operating_income"] * 1.5        # NAUKRI-sized: 150% of op. profit
    padded = {**filings, "Q00": {**filings["Q00"], "ebit": filings["Q00"]["ebit"] + other_income}}

    def score(books):
        raw = {s: {**{f: None for f in P.FEATURES}, **P.derived_features(st), "roe": 15.0,
                   "roce": 18.0} for s, st in books.items()}
        res = P.score_profile(quality, raw, {s: sector for s in raw},
                              lambda s: P.sleeves_for_sector(sector), features=P.FEATURES)
        return res.scores["Q00"].score

    before, after = score(filings), score(padded)
    assert before is not None and after is not None
    assert after <= before + 1e-12, f"{sector}: quality rose from {before:.3f} to {after:.3f}"


def test_a_sleeve_left_with_one_measure_says_so():
    """Yahoo has no ROCE and ROE for 1 of 14 pharma names, so pharma quality rests on gross margin
    alone. The trace (and the 'How this was ranked' panel) must say that, not just list two
    dropped features and leave the reader to work it out."""
    rng = np.random.default_rng(17)
    raw = {f"P{i:02d}": {**{f: float(rng.normal()) for f in P.FEATURES}, "roce": None, "roe": None}
           for i in range(15)}
    res = P.score_profile(P.DEFAULT_PROFILE, raw, {s: "Pharma" for s in raw},
                          lambda s: P.sleeves_for_sector("Pharma"), features=P.FEATURES)
    assert [t["text"] for t in res.thin_sleeves] == [
        "Pharma quality rests on gross margin alone (roce, roe not measured)"]
    assert "Pharma quality rests on gross margin alone" in res.trace_lines()
    raw_ok = {s: {**v, "roce": float(rng.normal()), "roe": float(rng.normal())} for s, v in raw.items()}
    full = P.score_profile(P.DEFAULT_PROFILE, raw_ok, {s: "Pharma" for s in raw},
                           lambda s: P.sleeves_for_sector("Pharma"), features=P.FEATURES)
    assert full.thin_sleeves == []


def test_research_only_metrics_are_never_scored():
    scored = {f for spec in P.SECTOR_SLEEVES.values() for members in spec.values() for f in members}
    forbidden = {"net_interest_margin", "gnpa", "nim", "casa", "credit_cost", "arpu", "order_book"}
    assert not forbidden & scored and not forbidden & set(P.FEATURES)
    assert set(P.RESEARCH_ONLY) == set(P.SECTOR_SLEEVES)          # every group states what it leaves to research


def test_a_metric_the_design_prescribes_but_no_feed_carries_is_dropped_with_its_reason():
    """FMCG value is 'P/E against its OWN 5-year median' - no feed has that history. It must not be
    replaced by sector-relative P/E (the comparison the design says is wrong for staples) and must
    say why the value sleeve is missing."""
    rng = np.random.default_rng(4)
    raw = {f"F{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(25)}
    for v in raw.values():
        v["pe_vs_own_median"] = None
    res = P.score_profile(P.DEFAULT_PROFILE, raw, {s: "FMCG" for s in raw},
                          lambda s: P.sleeves_for_sector("FMCG"), features=P.FEATURES)
    trace = res.trace_lines()
    assert "pe_vs_own_median dropped: measured for 0 of 25" in trace and "multi-year history" in trace
    assert res.scores["F00"].ranked and res.scores["F00"].flag == "scored on 4 of 5 sleeves"


def test_tags_move_a_name_to_the_right_group():
    assert P.sector_group("Chemicals") == "specialty_chem"
    assert P.sector_group("Chemicals", ["commodity_chemicals"]) == "cyclicals"
    assert P.sector_group("Infra", ["cement"]) == "cyclicals"
    assert P.sector_group("Financials", ["holding_co"]) == "holding"
    assert P.sector_group("Financials", ["irrelevant"]) == "banks"


STATEMENT = {"net_income": 100.0, "total_assets": 1000.0, "revenue": 800.0, "gross_profit": 320.0,
             "ebit": 160.0, "depreciation": 40.0, "cash_flow_ops": 150.0, "long_term_debt": 400.0,
             "receivables": 80.0}


def test_derived_ratios_are_the_textbook_formulae():
    d = P.derived_features({**STATEMENT, "operating_income": 160.0})
    assert d["roa"] == pytest.approx(0.10) and "ebit_margin" not in d     # EBIT is display-only
    assert P.derived_features({**STATEMENT, "operating_income": 120.0})["operating_margin"] == pytest.approx(0.15)
    assert P.derived_features(STATEMENT)["operating_margin"] is None      # no operating-income line: not measured
    assert d["gross_margin"] == pytest.approx(0.40) and d["asset_turnover"] == pytest.approx(0.80)
    assert d["cash_conversion"] == pytest.approx(1.5)
    assert d["debt_to_ebitda"] == pytest.approx(400 / 200) and d["ocf_to_ebitda"] == pytest.approx(0.75)
    assert d["receivable_days"] == pytest.approx(36.5) and d["ocf_to_assets"] == pytest.approx(0.15)
    assert P.derived_features({**STATEMENT, "market_cap": 4000.0})["price_to_sales"] == pytest.approx(5.0)


def test_derived_ratios_are_none_when_the_denominator_cannot_support_them():
    """Cash per rupee of a LOSS is not a number; a missing part is not a zero."""
    assert P.derived_features({**STATEMENT, "net_income": -50.0})["cash_conversion"] is None
    with_op = {**STATEMENT, "operating_income": 160.0}
    assert P.derived_features({**with_op, "operating_income": -300.0})["debt_to_ebitda"] is None
    assert P.derived_features({**with_op, "depreciation": None})["debt_to_ebitda"] is None
    # No operating income: EBITDA is unmeasured even though EBIT is present - never a fallback.
    d = P.derived_features(STATEMENT)
    assert d["debt_to_ebitda"] is None and d["ocf_to_ebitda"] is None
    assert P.derived_features({**STATEMENT, "market_cap": 4000.0, "revenue": 0.0})["price_to_sales"] is None
    assert P.derived_features({**STATEMENT, "market_cap": 4000.0, "revenue": -5.0})["price_to_sales"] is None
    assert P.derived_features(STATEMENT)["price_to_sales"] is None          # no cap in the statement
    assert all(v is None for v in P.derived_features(None).values())
    assert all(v is None for v in P.derived_features({}).values())


def test_a_real_sector_set_scores_end_to_end_on_the_mock_statements():
    adapter = get_adapter("mock", 502)
    rows = [r for r in adapter.universe() if r["sector"] == BANK][:30]
    symbols = [r["symbol"] for r in rows]
    statements = {s: adapter.financials(s)["current"] for s in symbols}
    from alphadesk.compute.indicators import compute_all, latest_indicator_set

    indicators = {s: latest_indicator_set(s, compute_all(adapter.history(s, 300))) for s in symbols}
    fundamentals = {s: adapter.fundamentals(s) for s in symbols}
    raw = P.raw_features(indicators, fundamentals, statements)
    res = P.score_profile(P.DEFAULT_PROFILE, raw, {s: BANK for s in symbols},
                          lambda s: P.sleeves_for_sector(BANK), features=P.FEATURES)
    assert len(res.order) == len(symbols) and not res.unranked

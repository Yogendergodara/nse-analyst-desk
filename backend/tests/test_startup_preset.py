"""preset.startup: recently listed companies, ranked for growth and cash runway (QUERY_ROUTING §5.3, H13).

What can break and would matter: an old company shown as 'recently listed' because its listing date
is unknown; a company with an unknown listing date treated as old OR as new; a growth score built on
a figure the feed does not carry (cash runway); a startup list ordered by the technical trend that
new listings barely have; the preset reaching a user who did not ask for it.
"""

from __future__ import annotations

import asyncio
from datetime import date

import numpy as np
import pandas as pd
import pytest

from alphadesk.adapters.mock_nse import MockNSEAdapter, get_adapter
from alphadesk.algo import ic as ic_module
from alphadesk.algo import new_listing as NL
from alphadesk.algo import profiles as P
from alphadesk.services import cycle
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

TODAY = date(2026, 9, 30)
ADAPTER = get_adapter("mock", 502)
UNIVERSE = ADAPTER.universe()


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


# ------------------------------------------------------------------ the features


CURRENT = {"revenue": 1000.0, "gross_profit": 400.0, "shares_outstanding": 110.0}
PREVIOUS = {"revenue": 800.0, "gross_profit": 280.0, "shares_outstanding": 100.0}


def test_gross_margin_trend_is_the_change_in_margin_in_percentage_points():
    assert NL.gross_margin_trend(CURRENT, PREVIOUS) == pytest.approx(40.0 - 35.0)


def test_dilution_is_the_percentage_increase_in_the_share_count():
    assert NL.dilution(CURRENT, PREVIOUS) == pytest.approx(10.0)
    assert NL.dilution({"shares_outstanding": 90.0}, PREVIOUS) == pytest.approx(-10.0)   # a buy-back


@pytest.mark.parametrize("current,previous", [
    (None, PREVIOUS), (CURRENT, None), ({}, {}), ({"revenue": 0.0, "gross_profit": 1.0}, PREVIOUS),
    ({"shares_outstanding": 100.0}, {"shares_outstanding": 0.0}),
])
def test_an_unmeasurable_feature_is_none_never_zero(current, previous):
    assert NL.gross_margin_trend(current, previous) is None or current == CURRENT
    assert NL.dilution(current, previous) is None or (current, previous) == (CURRENT, PREVIOUS)


def test_return_over_history_is_first_to_last_close():
    closes = pd.Series([100.0, 110.0, 150.0])
    assert NL.return_over_history(closes) == pytest.approx(50.0)
    assert NL.return_over_history(pd.Series([100.0])) is None
    assert NL.return_over_history(pd.Series([0.0, 5.0])) is None


def test_cash_runway_is_declared_but_never_measured_because_no_feed_has_a_cash_balance():
    """The design asks for cash / quarterly burn. No configured feed carries cash, so the feature
    exists only to be dropped by the coverage rule with its reason - not invented."""
    feature = P.FEATURES["cash_runway_quarters"]
    assert "cash" in feature.note.lower()
    assert NL.cash_runway_quarters({"cash_flow_ops": -50.0}) is None
    assert NL.cash_runway_quarters({"cash_flow_ops": 50.0}) is None


def test_years_since_listing_is_calendar_exact():
    assert NL.listed_within(date(2021, 9, 30), TODAY, 5) is True        # exactly five years: inside
    assert NL.listed_within(date(2021, 9, 29), TODAY, 5) is False
    assert NL.listed_within(None, TODAY, 5) is None                     # unknown is unknown


def test_the_startup_profile_is_declared_proper_and_finds_no_signal_in_noise():
    profile = P.PRESET_PROFILES["preset.startup"]
    assert profile.weights == {"growth": 0.35, "margin": 0.20, "runway": 0.20, "momentum": 0.15,
                               "dilution": 0.10}
    assert abs(sum(profile.weights.values()) - 1.0) < 1e-9 and profile.source
    assert profile.sleeve_spec is not None and "pe" not in str(profile.sleeve_spec) \
        and "roce" not in str(profile.sleeve_spec), "P/E and ROCE are meaningless when losses are normal"
    rng = np.random.default_rng(41)
    ics, hits, trials, n = [], 0, 150, 45
    for _ in range(trials):
        raw = {f"S{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(n)}
        res = P.score_profile(profile, raw, {s: "X" for s in raw}, lambda s: profile.sleeve_spec,
                              features=P.FEATURES)
        ic = ic_module.information_coefficient(
            np.array([res.scores[s].score for s in sorted(raw)]), rng.normal(size=n))
        ics.append(ic)
        t = ic * np.sqrt((n - 2) / (1 - ic * ic))
        hits += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    assert abs(np.mean(ics)) < 4.5 / np.sqrt(n - 1) / np.sqrt(trials) and hits / trials < 0.12


def test_a_startup_with_no_cash_figure_is_still_ranked_on_the_sleeves_it_has():
    """runway is 20% of the weight and unmeasurable for everyone: 80% remains, above the 60% floor,
    and each row says it was scored on 4 of 5 sleeves."""
    profile = P.PRESET_PROFILES["preset.startup"]
    rng = np.random.default_rng(2)
    raw = {f"S{i:02d}": {**{f: float(rng.normal()) for f in P.FEATURES}, "cash_runway_quarters": None}
           for i in range(30)}
    res = P.score_profile(profile, raw, {s: "X" for s in raw}, lambda s: profile.sleeve_spec,
                          features=P.FEATURES)
    assert len(res.order) == 30 and not res.unranked
    assert res.scores["S00"].flag == "scored on 4 of 5 sleeves"
    assert "cash_runway_quarters dropped" in res.trace_lines()


# ------------------------------------------------------------------ reading and resolving


def test_the_words_for_a_startup_are_read_as_the_preset():
    for text in ("top 10 startups to invest", "new age companies", "recently listed stocks", "next big thing"):
        r = _read(text)
        assert r.filters.preset == "preset.startup", text
    # 'new age tech' is the internet platforms (owner, 2026-10-05), not IT services.
    r = _read("top 10 new age tech companies")
    assert r.filters.preset == "preset.startup" and r.filters.sectors == ["Internet & Consumer Tech"]
    assert "startup" not in " ".join(r.ignored).lower() and "age" not in " ".join(r.ignored).lower()
    # The reader reads sectors from the text with triggers still in it; that is only safe while no
    # trigger is itself a sector phrase (else 'income stocks' could become a sector filter).
    from alphadesk.domain import concepts
    from alphadesk.services import themes
    assert not [t for c in concepts.CATALOGUE.values() for t in c.triggers if themes.parse_query(t).sectors]


def test_the_startup_label_does_not_promise_young_companies_it_cannot_check():
    """'Listed within 5 years' passes demergers of old businesses and IPOs of mature companies.
    Until listing route and founding year are recorded (NEXT_FIXES P-10), the label must say so,
    or a 1990s business carved out last year is shown to the user as a startup."""
    from alphadesk.domain.concepts import CATALOGUE
    text = CATALOGUE["preset.startup"].read_as
    assert text.startswith("Recently listed") and "demergers" in text and "established" in text


class Fundamentals(dict):
    pass


def _funds(dates):
    return {u["symbol"]: {"listing_date": dates.get(u["symbol"])} for u in UNIVERSE}


def _resolve(text, dates, today=TODAY):
    return asyncio.run(qr.resolve_reading(_read(text), UNIVERSE, _funds(dates), None, {}, today=today))


def test_only_companies_listed_within_five_years_pass_and_an_unknown_date_is_neither_old_nor_new():
    syms = [u["symbol"] for u in UNIVERSE][:8]
    dates = {syms[0]: date(2024, 3, 1), syms[1]: date(2022, 1, 5), syms[2]: date(2021, 9, 30),
             syms[3]: date(2019, 1, 1), syms[4]: date(1995, 6, 1), syms[5]: None}
    out = _resolve("top 10 startups", dates)
    assert set(out.symbols) == {syms[0], syms[1], syms[2]}
    assert out.dropped.get("listing date unknown", 0) >= 1, "unknown dates are counted, not passed"


def test_with_no_listing_dates_at_all_the_answer_is_empty_and_says_why():
    out = _resolve("top 10 startups", {})
    assert out.symbols == [] and out.emptied_by == "preset" and "listing date" in out.reason


def test_a_sector_and_the_preset_combine():
    it = [u["symbol"] for u in UNIVERSE if u["sector"] == "Internet & Consumer Tech"][:4]
    other = [u["symbol"] for u in UNIVERSE if u["sector"] == "Banking"][:2]
    dates = {s: date(2024, 1, 1) for s in it + other}
    out = _resolve("top 10 new age tech companies", dates)
    assert set(out.symbols) == set(it)


# ------------------------------------------------------------------ routing


def test_the_router_gives_startup_its_profile_history_minimum_and_ignores_tilts_that_do_not_apply():
    plan = _read("top 10 startups").plan
    data = R.DataAvailability(frozenset({"sector", "listing_date"}))
    p = R.route(plan, data)
    assert p.preset == "preset.startup" and p.min_history_bars == 64
    assert p.profile.sleeve_spec is not None and p.order_by == "profile_score"

    tilted = R.route(_read("growth startups").plan, data)
    assert tilted.tilts == () and any("startup" in i["why"] for i in tilted.ignored)
    assert tilted.profile.weights == p.profile.weights


def test_without_a_listing_date_source_the_preset_is_unavailable_not_applied():
    p = R.route(_read("top 10 startups").plan,
                R.DataAvailability(frozenset({"sector"}), {"listing_date": "the feed has no listing date"}))
    assert p.preset is None and p.unavailable[0] == {"id": "preset.startup",
                                                     "why": "the feed has no listing date"}


# ------------------------------------------------------------------ the cycle


class Listed(MockNSEAdapter):
    """The mock, with listing dates for some names and two whose whole history is short."""

    LISTED: dict[str, date] = {}
    SHORT = ("NSE200", "NSE201")           # padded names in a 400-name universe run NSE000-NSE245

    def listing_date(self, symbol):
        return self.LISTED.get(symbol, date(1996, 1, 1))

    def history(self, symbol, days, as_of=None):
        frame = super().history(symbol, days, as_of)
        return frame.iloc[-100:].copy() if symbol in self.SHORT else frame


@pytest.fixture(scope="module")
def listed_adapter():
    adapter = Listed(400)
    recent = [u["symbol"] for u in adapter.universe() if u["sector"] in ("IT", "Pharma")][:22]
    Listed.LISTED = {s: date(2024, 1, 1) for s in recent} | {s: date(2025, 12, 1) for s in Listed.SHORT}
    return adapter


def _pipeline(text, adapter):
    reading = _read(text)
    data = R.DataAvailability(frozenset({"sector", "listing_date"}))
    return reading, R.route(reading.plan, data)


def test_the_startup_run_ranks_only_recent_listings_by_the_startup_profile(listed_adapter):
    reading, pipeline = _pipeline("top 10 startups", listed_adapter)
    funds = {u["symbol"]: {"listing_date": listed_adapter.listing_date(u["symbol"])}
             for u in listed_adapter.universe()}
    eligible = asyncio.run(qr.resolve_reading(reading, listed_adapter.universe(), funds, None, {},
                                              today=TODAY))
    assert set(eligible.symbols) == set(Listed.LISTED)
    result = asyncio.run(cycle.run_cycle(listed_adapter, symbols=eligible.symbols, candidate_limit=40,
                                         pipeline=pipeline))
    queue = result.ranked_queue
    assert queue and {q["symbol"] for q in queue} <= set(Listed.LISTED)
    scores = [q["profile_score"] for q in queue]
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    assert result.profile_trace["profile"] == "preset.startup"
    dropped = {d["feature"] for d in result.profile_trace["dropped_features"]}
    assert "cash_runway_quarters" in dropped
    short = [q for q in queue if q["symbol"] in Listed.SHORT]
    assert short and all(any("short history" in f for f in q["flags"]) for q in short)


def test_an_ordinary_query_never_lets_a_short_history_in(listed_adapter):
    result = asyncio.run(cycle.run_cycle(listed_adapter, symbols=[u["symbol"] for u in
                                         listed_adapter.universe()][:60] + list(Listed.SHORT),
                                         candidate_limit=80))
    assert not {q["symbol"] for q in result.ranked_queue} & set(Listed.SHORT)
    assert {u["symbol"] for u in result.unranked} >= set(Listed.SHORT)

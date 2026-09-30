"""preset.dividend: companies that pay every year, ranked for yield and cover (QUERY_ROUTING §5.3, H10).

What can break and would matter: a company whose dividend record is UNKNOWN ranked as a zero-yield
payer (or as a payer at all); a payment dated 31 March counted in the wrong financial year; a lapsed
payer listed as a dividend stock; a cover built on free cash flow that no feed can compute; "safe
dividend stocks" losing either half of what was asked; the profile finding signal in noise.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alphadesk.adapters.mock_nse import MockNSEAdapter, get_adapter
from alphadesk.algo import dividend as D
from alphadesk.algo import ic as ic_module
from alphadesk.algo import profiles as P
from alphadesk.domain.constants import IST, stable_hash
from alphadesk.services import cycle
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

AS_OF = date(2026, 9, 30)
ADAPTER = get_adapter("mock", 502)
UNIVERSE = ADAPTER.universe()
DATA = R.DataAvailability(frozenset({"sector", "dividends", "market_cap", "size_cutoffs"}))


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


def _steady(first_fy: int, last_fy: int, amount: float = 10.0) -> D.Record:
    """One final dividend each financial year, ex-date 15 July (inside the FY that starts April)."""
    return tuple((date(fy - 1, 7, 15), amount) for fy in range(first_fy, last_fy + 1))


# ------------------------------------------------------------------ financial years


def test_financial_years_run_april_to_march_and_31_march_still_belongs_to_the_old_year():
    """A dividend with an ex-date of 31 March counted in the next year would make a company that
    paid every year look like it skipped one, and drop it."""
    assert D.financial_year(date(2026, 3, 31)) == 2026 and D.financial_year(date(2026, 4, 1)) == 2027
    assert D.last_completed_fy(date(2026, 3, 31)) == 2025          # FY2025-26 is open on its last day
    assert D.last_completed_fy(date(2026, 4, 1)) == 2026
    assert D.fy_label(2026) == "FY2025-26"

    paid = ((date(2023, 8, 1), 5.0), (date(2024, 8, 1), 5.0), (date(2026, 3, 31), 5.0))
    assert D.dividend_check(paid, AS_OF).status == "pass"
    moved = paid[:2] + ((date(2026, 4, 1), 5.0),)                  # one day later: FY2026-27
    verdict = D.dividend_check(moved, AS_OF)
    assert verdict.status == "fail" and "FY2025-26" in verdict.reasons[0]


# ------------------------------------------------------------------ the features


def test_trailing_yield_counts_only_ex_dates_in_the_365_days_to_as_of():
    rec = ((AS_OF - timedelta(days=365), 100.0),       # exactly a year ago: outside
           (AS_OF - timedelta(days=364), 4.0),
           (AS_OF, 6.0),                               # today: inside
           (AS_OF + timedelta(days=1), 100.0))         # not yet declared on as_of: point in time
    assert D.trailing_yield(rec, AS_OF, 200.0) == pytest.approx(100.0 * 10.0 / 200.0)
    assert D.trailing_yield(rec, AS_OF, 0.0) is None and D.trailing_yield(rec, AS_OF, None) is None


def test_consistency_is_paying_years_out_of_the_last_five_completed():
    assert D.dividend_consistency(_steady(2018, 2026), AS_OF) == 5.0
    gaps = tuple(p for p in _steady(2018, 2026) if D.financial_year(p[0]) not in (2022, 2024))
    assert D.dividend_consistency(gaps, AS_OF) == 3.0
    assert D.dividend_consistency((), AS_OF) == 0.0                # a confirmed nothing is a real 0


def test_dps_growth_is_the_three_year_compound_rate_and_none_from_nothing():
    rec = ((date(2022, 7, 1), 10.0), (date(2023, 7, 1), 11.0), (date(2024, 7, 1), 12.1),
           (date(2025, 7, 1), 13.31))                               # FY2023 ... FY2026
    assert D.dps_growth(rec, AS_OF) == pytest.approx(10.0)
    assert D.dps_growth(rec[1:], AS_OF) is None, "no dividend in FY2023: growth from nothing has no rate"
    assert D.dps_growth(None, AS_OF) is None


STATEMENT = {"net_income": 1000.0, "shares_outstanding": 100.0, "cash_flow_ops": 2000.0}


def test_payout_ratio_is_dps_over_eps_and_cover_is_operating_cash_flow_over_dividends_paid():
    rec = ((date(2026, 7, 1), 5.0),)
    assert D.eps(STATEMENT) == pytest.approx(10.0)
    assert D.payout_ratio(rec, AS_OF, STATEMENT) == pytest.approx(50.0)
    assert D.cfo_coverage(rec, AS_OF, STATEMENT) == pytest.approx(2000.0 / (5.0 * 100.0))
    loss = {**STATEMENT, "net_income": -10.0}
    assert D.payout_ratio(rec, AS_OF, loss) is None and D.pays_on_a_loss(rec, AS_OF, loss)
    assert D.payout_ratio(rec, AS_OF, {}) is None and D.cfo_coverage(rec, AS_OF, {}) is None
    assert D.cfo_coverage((), AS_OF, STATEMENT) is None, "no dividend paid: cover is undefined, not 0"


def test_free_cash_flow_cover_is_declared_and_never_measured():
    """No configured feed extracts capital expenditure, so an FCF figure would be invented. It is
    declared, dropped by the coverage rule with its reason, and operating cash flow carries cover."""
    assert D.fcf_coverage(_steady(2020, 2026), AS_OF, STATEMENT) is None
    assert "capital expenditure" in P.FEATURES["fcf_coverage"].note
    assert D.DIVIDEND.sleeve_spec["cover"] == {"fcf_coverage": 0.5, "cfo_coverage": 0.5}


# ------------------------------------------------------------------ None is not 0


def test_unknown_history_is_none_and_an_empty_record_is_zero_only_with_prices():
    """H10's real example: a renamed ticker (ZOMATO) returns an empty series AND no prices, which
    looks exactly like a company that never paid. It must be 'unknown', never a confirmed zero."""
    assert D.record(None, has_prices=True) is None
    assert D.record([], has_prices=False) is None
    assert D.record([(date(2025, 1, 1), float("nan"))], has_prices=True) is None   # unreadable
    assert D.record([], has_prices=True) == ()
    assert D.trailing_yield(None, AS_OF, 100.0) is None
    assert D.trailing_yield((), AS_OF, 100.0) == 0.0
    unknown = D.dividend_check(None, AS_OF)
    assert unknown.status == "insufficient" and unknown.reasons == [D.UNAVAILABLE]
    assert D.dividend_check((), AS_OF).status == "fail"


def test_unknown_history_is_excluded_as_unavailable_when_resolving_not_as_a_non_payer():
    payer, unknown, zero = (u["symbol"] for u in UNIVERSE[:3])
    funds = {payer: {"dividends": _steady(2019, 2026)}, unknown: {"dividends": None},
             zero: {"dividends": ()}}
    out = asyncio.run(qr.resolve_reading(_read("best dividend stocks"), UNIVERSE[:3], funds,
                                         None, {}, today=AS_OF))
    assert out.symbols == [payer]
    step = next(s for s in out.steps if s["step"] == "eligibility.dividend_history")
    assert step["removed"] == {D.UNAVAILABLE: 1, D.NOT_PAID: 1}


def test_with_no_dividend_record_at_all_the_answer_is_empty_and_says_why():
    out = asyncio.run(qr.resolve_reading(_read("best dividend stocks"), UNIVERSE, {}, None, {},
                                         today=AS_OF))
    assert out.symbols == [] and out.emptied_by == "preset" and "dividend history" in out.reason
    p = R.route(_read("best dividend stocks").plan,
                R.DataAvailability(frozenset({"sector"}), {"dividends": "no dividend feed"}))
    assert p.preset is None and p.unavailable[0] == {"id": "preset.dividend", "why": "no dividend feed"}


def test_a_lapsed_payer_is_not_eligible_and_says_which_years_it_missed():
    stopped = _steady(2015, 2024)
    verdict = D.dividend_check(stopped, AS_OF)
    assert verdict.status == "fail" and "FY2024-25" in verdict.reasons[0] \
        and "FY2025-26" in verdict.reasons[0] and "FY2023-24" not in verdict.reasons[0]
    skipped = tuple(p for p in _steady(2015, 2026) if D.financial_year(p[0]) != 2025)
    assert D.dividend_check(skipped, AS_OF).status == "fail"
    assert D.dividend_consistency(skipped, AS_OF) == 4.0
    assert D.dividend_check(_steady(2024, 2026), AS_OF).status == "pass"


# ------------------------------------------------------------------ flags


def test_a_payout_above_earnings_is_flagged_and_so_is_a_dividend_paid_on_a_loss():
    feats = {"A": {"payout_ratio": 140.0, "trailing_yield": 3.0},
             "B": {"payout_ratio": 100.0, "trailing_yield": 3.0},       # exactly 100%: not above
             "C": {"payout_ratio": None, "trailing_yield": 3.0}}
    flags = D.row_flags(feats, loss_payers=["C"])
    assert "paying more than it earns" in flags["A"][0] and "140%" in flags["A"][0]
    assert "B" not in flags and "loss" in flags["C"][0]


def test_only_the_top_2_percent_of_yields_are_flagged_and_never_in_a_set_too_small_to_rank():
    many = {f"S{i:03d}": {"trailing_yield": 1.0 + i / 100.0} for i in range(100)}
    flagged = {s for s, f in D.row_flags(many).items() if any("yield trap" in x for x in f)}
    assert flagged == {"S099", "S098"}
    few = {f"S{i}": {"trailing_yield": float(i)} for i in range(D.YIELD_TRAP_MIN_SET - 1)}
    assert D.row_flags(few) == {}, "a 'top 2%' of fourteen names is not a cross-section"


# ------------------------------------------------------------------ the profile


def test_the_dividend_profile_is_declared_proper_and_finds_no_signal_in_noise():
    profile = P.PRESET_PROFILES["preset.dividend"]
    assert profile.weights == {"yield": 0.35, "cover": 0.25, "consistency": 0.20,
                               "dps_growth": 0.10, "quality": 0.10}
    assert abs(sum(profile.weights.values()) - 1.0) < 1e-9 and profile.source
    rng = np.random.default_rng(43)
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


# ------------------------------------------------------------------ reading and routing


def test_the_words_for_income_are_read_as_the_dividend_preset():
    for text in ("best dividend stocks", "dividend paying companies", "passive income stocks",
                 "high yield stocks", "income stocks", "dividand stocks"):
        r = _read(text)
        assert r.filters.preset == "preset.dividend", text
        left = " ".join(r.ignored).lower()
        assert "dividend" not in left and "income" not in left and "yield" not in left, text


def test_safe_dividend_stocks_is_ranked_as_beginner_and_must_still_be_dividend_payers():
    """§7.2: the first-named preset is primary; the second's eligibility applies, its profile does
    not. Reading 'safe dividend stocks' as either half alone loses what was asked."""
    r = _read("safe dividend stocks")
    assert r.filters.preset == "preset.beginner" and r.filters.secondary_presets == ["preset.dividend"]
    assert "Beginner-safe" in r.read_as and "Dividend payers" in r.read_as
    p = R.route(r.plan, DATA)
    assert p.preset == "preset.beginner" and p.profile.weights == P.PRESET_PROFILES["preset.beginner"].weights
    assert D.ELIGIBILITY_RULE in p.secondary_eligibility and "beginner.beta" in p.eligibility
    assert any("preset.dividend is secondary" in c for c in p.conflicts)
    assert any("cut" in q for q in p.research_questions), "the dividend question is still asked"
    # Named the other way round, dividend ranks and the beginner rules still apply.
    flipped = R.route(_read("dividend stocks for beginners").plan, DATA)
    assert flipped.preset == "preset.dividend" and "beginner.beta" in flipped.secondary_eligibility


def test_the_router_gives_the_dividend_preset_its_own_profile_and_ignores_tilts():
    p = R.route(_read("best dividend stocks").plan, DATA)
    assert p.preset == "preset.dividend" and p.order_by == "profile_score"
    assert p.profile.sleeve_spec == D.DIVIDEND.sleeve_spec and p.eligibility == (D.ELIGIBILITY_RULE,)
    tilted = R.route(_read("growth dividend stocks").plan, DATA)
    assert tilted.tilts == () and tilted.profile.weights == p.profile.weights


# ------------------------------------------------------------------ the adapters


def test_the_yahoo_adapter_reads_the_series_and_never_the_summary_fields():
    """H10, measured: Yahoo's `trailingAnnualDividendRate` is 0.0 for ITC, ONGC and POWERGRID, all
    real payers. Reading it would rank the biggest payers as paying nothing."""
    import pandas as pd

    from tests.test_yfinance_adapter import INFO, _adapter

    series = pd.Series([6.5, 7.5, 0.0], index=pd.to_datetime(
        ["2025-06-03", "2026-05-28", "2026-06-01"]).tz_localize("Asia/Kolkata"))
    summary_says_nothing = {**INFO, "trailingAnnualDividendRate": 0.0, "dividendYield": 0.0}
    adapter = _adapter(dividends=series, info=summary_says_nothing)
    assert adapter.dividends("RELIANCE") == [(date(2025, 6, 3), 6.5), (date(2026, 5, 28), 7.5)]
    assert _adapter().dividends("RELIANCE") == [], "an empty answer; `record` decides what it means"
    assert _adapter(dividends=RuntimeError("rate limited")).dividends("RELIANCE") is None


def test_the_mock_has_payers_lapsed_payers_never_payers_and_unknowns():
    """Without all four the preset's branches run only in hand-made fixtures."""
    today = datetime.now(IST).date()
    seen = {"pass": 0, D.NOT_PAID: 0, D.UNAVAILABLE: 0, "never": 0}
    for u in UNIVERSE:
        payments = ADAPTER.dividends(u["symbol"])
        verdict = D.dividend_check(D.record(payments, has_prices=True), today)
        seen[D.category(verdict) or "pass"] += 1
        seen["never"] += payments == []
    lapsed = seen[D.NOT_PAID] - seen["never"]
    assert min(seen["pass"], lapsed, seen["never"], seen[D.UNAVAILABLE]) > 10, seen
    assert ADAPTER.dividends(UNIVERSE[5]["symbol"]) == ADAPTER.dividends(UNIVERSE[5]["symbol"])


# ------------------------------------------------------------------ the cycle


class Paying(MockNSEAdapter):
    """The mock with a dividend record chosen per test: payers, unknowns, and everyone else pays nothing."""

    PAYERS: set = set()
    UNKNOWN: set = set()

    def dividends(self, symbol):
        if symbol in self.UNKNOWN:
            return None
        if symbol not in self.PAYERS:
            return []
        today = datetime.now(IST).date()
        amount = 2.0 + (stable_hash(symbol) % 40) / 4.0
        return [(date(y, 7, 15), amount) for y in range(today.year - 8, today.year + 1)
                if date(y, 7, 15) <= today]


@pytest.fixture(scope="module")
def paying():
    adapter = Paying(400)
    symbols = [u["symbol"] for u in adapter.universe()][:90]
    Paying.PAYERS = set(symbols[::2])
    Paying.UNKNOWN = set(symbols[1::6])
    return adapter, symbols


def test_in_a_dividend_run_unknown_history_is_unavailable_and_only_payers_are_ranked(paying):
    """The None != 0 failure in the cycle itself: a name whose record the feed could not give must
    be excluded as 'dividend history unavailable', not ranked with a zero yield or as a non-payer."""
    adapter, symbols = paying
    pipeline = R.route(_read("best dividend stocks").plan, DATA)
    result = asyncio.run(cycle.run_cycle(adapter, symbols=symbols, candidate_limit=60, pipeline=pipeline))
    queue = result.ranked_queue
    assert queue and {q["symbol"] for q in queue} <= Paying.PAYERS
    scores = [q["profile_score"] for q in queue]
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    reasons = {u["symbol"]: u for u in result.unranked if u["stage"] == "preset"}
    unknown = [reasons[s] for s in Paying.UNKNOWN if s in reasons]
    assert unknown and all(u["reason"] == D.UNAVAILABLE and u["rule"] == D.UNAVAILABLE for u in unknown)
    zero = [u for s, u in reasons.items() if s not in Paying.PAYERS | Paying.UNKNOWN]
    assert zero and all(u["reason"].startswith(D.NOT_PAID) for u in zero)
    assert result.profile_trace["profile"] == "preset.dividend"
    assert "fcf_coverage" in {d["feature"] for d in result.profile_trace["dropped_features"]}


def test_the_cycle_applies_the_secondary_dividend_rule_under_the_beginner_profile(paying):
    adapter, symbols = paying
    pipeline = R.route(_read("safe dividend stocks").plan, DATA)
    result = asyncio.run(cycle.run_cycle(adapter, symbols=symbols, candidate_limit=60, pipeline=pipeline))
    assert {q["symbol"] for q in result.ranked_queue} <= Paying.PAYERS
    assert result.profile_trace["profile"].startswith("preset.beginner")
    rules = {u.get("rule") for u in result.unranked if u["stage"] == "preset"}
    assert D.NOT_PAID in rules and "not beginner-safe" in rules


def test_the_safety_floor_bad_books_are_never_a_buy_under_the_dividend_preset():
    """ZZINSOLV / ZZAGGRES are the synthetic bad-books fixtures and (in the mock) pay 150% of their
    earnings. The forensic veto outranks the profile; the payout flag says what it sees."""
    pipeline = R.route(_read("best dividend stocks").plan, DATA)
    symbols = [u["symbol"] for u in UNIVERSE][:40] + ["ZZINSOLV", "ZZAGGRES"]
    result = asyncio.run(cycle.run_cycle(ADAPTER, symbols=symbols, candidate_limit=60, pipeline=pipeline))
    rows = {q["symbol"]: q for q in result.ranked_queue}
    assert {"ZZINSOLV", "ZZAGGRES"} & set(rows), "the fixtures are payers and should be ranked"
    for s in ("ZZINSOLV", "ZZAGGRES"):
        if s in rows:
            assert rows[s]["action"] not in ("BUY", "ACCUMULATE"), (s, rows[s]["action"])
            assert any("paying more than it earns" in f for f in rows[s]["flags"])


# ------------------------------------------------------------------ through the running app


@pytest.fixture(scope="module")
def app_client():
    import alphadesk.api.app as app_module
    from alphadesk.security.auth import Role

    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        email, password = "dividend@example.com", "Str0ng!Passphrase42"
        c.post("/api/auth/register", json={"email": email, "password": password})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = c.post("/api/auth/login", json={"email": email, "password": password}).json()["access_token"]
        yield app_module, c, {"Authorization": f"Bearer {token}"}


def _ask(app_client, monkeypatch, query):
    import alphadesk.api.filtered_routes as routes
    from alphadesk.agents.research_verdict import Verdict
    from alphadesk.services.filtered_top import VerdictCache

    app_module, client, headers = app_client

    class Approve:
        async def judge(self, candidate, reading_text, questions=()):
            return Verdict(symbol=candidate.symbol, verdict="approve", summary="fine")

    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: Approve())
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    res = client.post("/api/picks/filtered", json={"query": query}, headers=headers)
    assert res.status_code == 200, res.text
    return app_module, res.json()


def _all_payers(adapter, rows):
    today = datetime.now(IST).date()
    return all(D.dividend_check(D.record(adapter.dividends(r["symbol"]), has_prices=True), today)
               .status == "pass" for r in rows)


def test_a_dividend_query_through_the_app_lists_only_eligible_payers_by_profile_score(
        app_client, monkeypatch):
    app_module, out = _ask(app_client, monkeypatch, "best dividend stocks")
    assert out["pipeline"]["preset"] == "preset.dividend" and out["ranked_for"] == "dividend profile"
    assert out["rows"] and _all_payers(app_module.adapter, out["rows"])
    scores = [r["profile_score"] for r in out["rows"]]
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    step = next(s for s in out["trace"]["steps"] if s["step"] == "eligibility.dividend_history")
    assert step["removed"].get(D.UNAVAILABLE, 0) > 0 and step["removed"].get(D.NOT_PAID, 0) > 0
    assert "fcf_coverage" in {d["feature"] for d in out["trace"]["dropped_features"]}
    assert "Dividend payers" in out["read_as"]["text"]


def test_safe_dividend_stocks_through_the_app_are_beginner_ranked_payers(app_client, monkeypatch):
    app_module, out = _ask(app_client, monkeypatch, "safe dividend stocks")
    assert out["pipeline"]["preset"] == "preset.beginner" and out["ranked_for"] == "beginner profile"
    assert D.ELIGIBILITY_RULE in out["pipeline"]["secondary_eligibility"]
    assert out["rows"] and _all_payers(app_module.adapter, out["rows"])
    names = [s["step"] for s in out["trace"]["steps"]]
    assert "eligibility.dividend_history" in names and "eligibility.preset.beginner" in names
    beginner = next(s for s in out["trace"]["steps"] if s["step"] == "eligibility.preset.beginner")
    assert beginner["in"] - beginner["out"] == sum(beginner.get("removed", {}).values()) > 0

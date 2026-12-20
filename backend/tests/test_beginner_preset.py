"""preset.beginner (QUERY_ROUTING §5.3, H8).

What can break and would matter: a word like 'safe' read as nothing; a beginner list that contains a
small cap or a hugely volatile name; a name whose safety could not be checked being shown as safe;
the always-on forensic veto being softened by a preset; the preset profile manufacturing signal.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import ic as ic_module
from alphadesk.algo import presets as PR
from alphadesk.algo import profiles as P
from alphadesk.services import cycle
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

ADAPTER = get_adapter("mock", 502)
UNIVERSE = ADAPTER.universe()


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


def test_the_words_a_beginner_uses_are_read_as_the_preset():
    for text in ("safe stocks for beginners", "starter stocks", "low risk stocks", "first time investor"):
        r = _read(text)
        assert r.filters.preset == "preset.beginner", text
        assert "beginner" in r.plan.ids()[0] or r.plan.ids()[0] == "preset.beginner"
        left = " ".join(r.ignored).lower()
        assert "safe" not in left and "beginner" not in left and "starter" not in left


def test_a_beginner_who_names_a_size_keeps_the_size_and_the_preset():
    r = _read("beginner small cap")
    assert r.filters.preset == "preset.beginner" and r.filters.size == "small"


def test_the_preset_alone_is_restricted_to_large_and_mid_caps_and_an_explicit_size_wins():
    """The size rule is part of the preset, but 'beginner small cap' is a stated request."""
    funds = {u["symbol"]: {"market_cap": (ADAPTER.fundamentals(u["symbol"]) or {}).get("market_cap")}
             for u in UNIVERSE}
    bands = {}

    class Sizes:
        available = True

        def band_of(self, symbol):
            return bands[symbol]

    for i, u in enumerate(UNIVERSE):
        bands[u["symbol"]] = ("large", "mid", "small")[i % 3]

    plain = asyncio.run(qr.resolve_reading(_read("safe stocks for beginners"), UNIVERSE, funds, Sizes(), {}))
    assert plain.symbols and {bands[s] for s in plain.symbols} == {"large", "mid"}
    small = asyncio.run(qr.resolve_reading(_read("beginner small cap"), UNIVERSE, funds, Sizes(), {}))
    assert small.symbols and {bands[s] for s in small.symbols} == {"small"}


def test_a_preset_alone_is_something_understood_but_without_a_size_classification_it_says_so():
    class NoSizes:
        available = False
        unavailable_reason = "the AMFI list has expired"

    out = asyncio.run(qr.resolve_reading(_read("safe stocks for beginners"), UNIVERSE, {}, NoSizes(), {}))
    assert out.symbols == [] and out.emptied_by == "preset" and "expired" in out.reason


GOOD = dict(forecast_vol=20.0, vol_median=25.0, illiquidity_percentile=30.0, altman_measured=True,
            altman_distressed=False, beneish_measured=True, beneish_m=-2.5, beta=0.9)


def test_a_name_that_clears_every_beginner_rule_passes():
    assert PR.beginner_check(GOOD).status == "pass"


@pytest.mark.parametrize("change,fragment", [
    ({"forecast_vol": 30.0}, "volatil"),
    ({"illiquidity_percentile": 60.0}, "liquid"),
    ({"altman_distressed": True}, "distress"),
    ({"beta": 1.5}, "beta"),
])
def test_each_rule_excludes_on_its_own_with_its_reason(change, fragment):
    v = PR.beginner_check({**GOOD, **change})
    assert v.status == "fail" and fragment in v.reasons[0].lower()


@pytest.mark.parametrize("change", [
    {"forecast_vol": 25.0}, {"illiquidity_percentile": 50.0}, {"beta": 1.2},
])
def test_the_boundaries_pass(change):
    assert PR.beginner_check({**GOOD, **change}).status == "pass"


@pytest.mark.parametrize("missing", ["forecast_vol", "illiquidity_percentile", "beta"])
def test_a_safety_input_that_could_not_be_measured_is_insufficient_never_a_pass(missing):
    v = PR.beginner_check({**GOOD, missing: None})
    assert v.status == "insufficient" and "could not be measured" in v.reasons[0]
    v = PR.beginner_check({**GOOD, "altman_measured": False})
    assert v.status == "insufficient" and "altman" in v.reasons[0].lower()


def test_the_preset_profile_is_proper_declared_and_finds_no_signal_in_noise():
    profile = P.PRESET_PROFILES["preset.beginner"]
    assert abs(sum(profile.weights.values()) - 1.0) < 1e-9 and profile.source
    assert profile.weights == {"quality": 0.40, "low_vol": 0.35, "value": 0.15, "momentum": 0.10}
    rng = np.random.default_rng(31)
    ics, hits, trials, n = [], 0, 150, 45
    for _ in range(trials):
        raw = {f"S{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(n)}
        res = P.score_profile(profile, raw, {s: "X" for s in raw}, P.default_sleeves, features=P.FEATURES)
        ic = ic_module.information_coefficient(
            np.array([res.scores[s].score for s in sorted(raw)]), rng.normal(size=n))
        ics.append(ic)
        t = ic * np.sqrt((n - 2) / (1 - ic * ic))
        hits += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    assert abs(np.mean(ics)) < 4.5 / np.sqrt(n - 1) / np.sqrt(trials) and hits / trials < 0.12


def test_the_router_gives_the_preset_its_profile_gates_and_questions():
    plan = _read("safe stocks for beginners").plan
    data = R.DataAvailability(frozenset({"sector", "market_cap", "size_cutoffs"}))
    p = R.route(plan, data)
    assert p.preset == "preset.beginner" and p.profile.weights == P.PRESET_PROFILES["preset.beginner"].weights
    assert p.order_by == "profile_score" and set(R.ALWAYS_ON_GATES) <= set(p.gates)
    assert p.research_questions and "beginner.beta" in p.eligibility


def test_a_preset_that_needs_a_size_classification_is_unavailable_without_one():
    data = R.DataAvailability(frozenset({"sector"}), {"size_cutoffs": "the AMFI list has expired"})
    p = R.route(_read("safe stocks for beginners").plan, data)
    assert p.preset is None and p.unavailable[0]["id"] == "preset.beginner"


@pytest.mark.parametrize("text", ["safe stocks for beginners", "momentum stocks", "cheap quality stocks",
                                  "large cap value stocks"])
def test_the_safety_floor_a_company_with_bad_books_is_never_a_buy_under_any_preset_or_tilt(text):
    """The always-on forensic veto outranks every profile: ZZINSOLV / ZZAGGRES are the fixture
    companies with deliberately bad books. Whatever the query, they are absent, AVOID or
    INSUFFICIENT_DATA - never BUY or ACCUMULATE."""
    plan = _read(text).plan
    pipeline = R.route(plan, R.DataAvailability(frozenset({"sector", "market_cap", "size_cutoffs"})))
    symbols = [u["symbol"] for u in UNIVERSE][:70] + ["ZZINSOLV", "ZZAGGRES"]
    result = asyncio.run(cycle.run_cycle(ADAPTER, symbols=symbols, candidate_limit=80, pipeline=pipeline))
    for row in result.ranked_queue:
        if row["symbol"] in ("ZZINSOLV", "ZZAGGRES"):
            assert row["action"] not in ("BUY", "ACCUMULATE"), (text, row["symbol"], row["action"])


def test_in_a_beginner_run_names_that_fail_a_rule_are_excluded_with_the_reason_not_listed():
    plan = _read("safe stocks for beginners").plan
    pipeline = R.route(plan, R.DataAvailability(frozenset({"sector", "market_cap", "size_cutoffs"})))
    symbols = [u["symbol"] for u in UNIVERSE][:90]
    result = asyncio.run(cycle.run_cycle(ADAPTER, symbols=symbols, candidate_limit=80, pipeline=pipeline))
    excluded = [u for u in result.unranked if "beginner-safe" in u["reason"]]
    assert excluded, "on 90 mock names some are above the median volatility"
    listed = {q["symbol"] for q in result.ranked_queue}
    assert not listed & {u["symbol"] for u in excluded}
    assert all(u["reason"].startswith("not beginner-safe") for u in excluded)
    assert len(listed) < len(symbols)


def test_the_label_does_not_claim_a_size_rule_the_user_overrode():
    """'beginner small cap' must not read 'Small cap · Beginner-safe: large/mid cap'."""
    text = _read("beginner small cap").read_as
    assert "Small cap" in text and "large/mid" not in text and "size rule overridden" in text
    assert "large/mid cap" in _read("safe stocks for beginners").read_as


def test_a_user_can_drop_a_preset_or_tilts_the_reader_guessed():
    """One click removes a mis-read 'safe' (or 'growth') and re-runs without it."""
    r = _read("safe growth stocks")
    assert r.filters.preset == "preset.beginner" and r.filters.tilts == ["tilt.growth"]
    dropped = qr.apply_correction(r, drop=("preset", "tilts"))
    assert dropped.filters.preset is None and dropped.filters.tilts == []

"""Stage 6: does a scoring profile's order predict what followed? (QUERY_ROUTING §5b rule 12, H19)

Every profile ships with declared weights that were never fitted; this is the only place their
order is checked against outcomes. The failures that matter: a profile called "significant" on
noise because twenty profiles were tested and the best one reported, a thin sample read as a
finding, a backwards profile reported as merely weak, and ranker-ordered rows (no profile score)
counted as if they had one. Every number here is synthetic; nothing has matured on real data.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
import alphadesk.api.filtered_routes as routes
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research_verdict import Verdict
from alphadesk.algo import ic
from alphadesk.data.store import MemoryStore
from alphadesk.security.auth import Role
from alphadesk.services.filtered_top import (
    Candidate, Deps, Eligible, FilteredTopConfig, RankOutcome, VerdictCache, run_filtered_top,
)
from alphadesk.services.research_effect import research_effect_report

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
WINDOW = {21: 30, 63: 89}             # calendar days per horizon, as the report computes them


def _obs(profile, horizon, periods, names=15, rng=None, beta=0.0):
    """`periods` non-overlapping ranked lists; forward = beta * score + noise."""
    rng = rng if rng is not None else np.random.default_rng(0)
    out = []
    for k in range(periods):
        score = rng.normal(size=names)
        forward = beta * score + rng.normal(size=names)
        for i in range(names):
            out.append({"profile": profile, "horizon": horizon,
                        "cross_section": f"{profile}|{horizon}|{k}",
                        "decided": T0 + timedelta(days=k * (WINDOW[horizon] + 1)),
                        "symbol": f"S{i:02d}", "score": float(score[i]),
                        "forward": float(forward[i])})
    return out


def _by_profile(result, horizon=21):
    return {t["profile"]: t for t in result["tests"] if t["horizon_sessions"] == horizon}


# ------------------------------------------------------------------ the refusal


def test_on_thin_data_every_profile_says_cannot_tell_yet():
    """Four months of matured lists is not a finding. Each profile must say 'cannot tell yet'
    with no p-value to misread, and a profile with nothing matured reports None, not 0.0."""
    rows = []
    for profile in ("size.mid", "preset.beginner", "default+tilt.growth"):
        for k in range(4):
            decided = NOW - timedelta(days=60 + 31 * k)
            rows += [_row(f"S{i:02d}", decided, request=f"{profile}-{k}", profile=profile,
                          score=float(i)) for i in range(12)]
    rows += [_row(f"S{i:02d}", NOW - timedelta(days=2), request="fresh", profile="size.small",
                  score=float(i)) for i in range(12)]

    out = _report(rows)["profile_ic"]

    tests = {t["profile"]: t for t in out["tests"]}
    assert set(tests) == {"size.mid", "preset.beginner", "default+tilt.growth", "size.small"}
    assert all(t["label"] == ic.LABEL_CANNOT_TELL for t in tests.values())
    assert all(t["p_value"] is None and t["survives_fdr"] is None and t["t_stat"] is None
               for t in tests.values())
    assert tests["size.mid"]["periods"] == 4 and tests["size.mid"]["periods_needed"] == ic.MIN_PERIODS
    assert tests["size.small"]["mean_ic"] is None, "nothing matured is None, never 0.0"
    assert tests["size.small"]["unmatured"] == 12
    assert out["measured"] is False and out["tested"] == 0 and out["discoveries"] == 0
    assert "cannot tell yet" in out["reason"]


def test_one_period_short_of_the_minimum_is_not_tested_and_at_the_minimum_it_is():
    """The boundary is the existing MIN_PERIODS, not a looser one invented for this report."""
    rng = np.random.default_rng(3)
    short = ic.profile_ic(_obs("P", 21, ic.MIN_PERIODS - 1, rng=rng, beta=1.0), WINDOW)
    enough = ic.profile_ic(_obs("P", 21, ic.MIN_PERIODS, rng=rng, beta=1.0), WINDOW)
    assert short["tests"][0]["label"] == ic.LABEL_CANNOT_TELL and short["tested"] == 0
    assert enough["tests"][0]["label"] == ic.LABEL_SIGNIFICANT and enough["tested"] == 1


def test_lists_whose_windows_overlap_are_one_period_not_many():
    """Twelve lists a day apart share almost every forward day. Counting them as twelve periods
    is breadth-as-sample-size in time and would make one month look like a year of evidence."""
    rng = np.random.default_rng(5)
    rows = _obs("P", 21, ic.MIN_PERIODS, rng=rng, beta=1.0)
    for row in rows:                       # squeeze all twelve lists into twelve days
        k = int(row["cross_section"].rsplit("|", 1)[1])
        row["decided"] = T0 + timedelta(days=k)
    test = ic.profile_ic(rows, WINDOW)["tests"][0]
    assert test["label"] == ic.LABEL_CANNOT_TELL
    assert test["periods"] == 1 and test["overlapping_skipped"] == ic.MIN_PERIODS - 1


# ------------------------------------------------------------------ the null


def test_the_null_many_random_profiles_give_essentially_no_discoveries_after_correction():
    """Twenty profile x horizon tests on pure noise: uncorrected p < 0.05 'finds' a profile in
    a large share of draws. After Benjamini-Hochberg across all of them, almost none survive -
    under the complete null BH at FDR 0.10 claims anything in at most ~10% of draws."""
    trials, nominal, draws_with_any, clean_rescue = 20, 0, 0, 0
    for trial in range(trials):
        rng = np.random.default_rng(1000 + trial)
        observations = []
        for p in range(10):
            for horizon in (21, 63):
                observations += _obs(f"P{p}", horizon, ic.MIN_PERIODS, rng=rng)
        out = ic.profile_ic(observations, WINDOW)
        assert out["tested"] == 20
        nominal += out["nominal_below_0_05"]
        draws_with_any += out["discoveries"] > 0
        clean_rescue += out["nominal_below_0_05"] > 0 and out["discoveries"] == 0

    assert nominal >= 10, "uncorrected testing should have 'found' something in noise"
    assert clean_rescue >= 5, "correction must be what removed those 'findings'"
    assert draws_with_any <= 5, f"{draws_with_any}/{trials} noise draws claimed a discovery"


# ------------------------------------------------------------------ real signal, both signs


def test_a_planted_signal_in_one_profile_is_found_among_noise():
    rng = np.random.default_rng(11)
    observations = _obs("REAL", 21, 18, rng=rng, beta=0.6)
    for p in range(19):
        observations += _obs(f"NOISE{p}", 21, 18, rng=rng)
    tests = _by_profile(ic.profile_ic(observations, WINDOW))

    assert tests["REAL"]["label"] == ic.LABEL_SIGNIFICANT and tests["REAL"]["mean_ic"] > 0.2
    assert tests["REAL"]["spread_agrees"] is True
    assert sum(t["label"] != ic.LABEL_NOT_SIGNIFICANT for t in tests.values()) <= 2


def test_a_planted_negative_signal_is_labelled_inverted_not_weak():
    """A profile that orders names backwards is the louder finding; calling it 'not
    significant' or 'weak' would hide that acting on it loses money."""
    rng = np.random.default_rng(12)
    observations = _obs("BACKWARDS", 21, 18, rng=rng, beta=-0.6)
    for p in range(9):
        observations += _obs(f"NOISE{p}", 21, 18, rng=rng)
    test = _by_profile(ic.profile_ic(observations, WINDOW))["BACKWARDS"]

    assert test["label"] == ic.LABEL_INVERTED and test["mean_ic"] < -0.2
    assert "backwards" in test["reason"] and test["survives_fdr"] is True


def test_correction_runs_across_profiles_and_horizons_together():
    """A modest profile passes when it is the only test, and would pass if BH ran per horizon
    (it shares 21 sessions with one other test). Run jointly with the 63-session tests, the same
    p-value is exactly what forty tests of noise produce, and it must not survive."""
    modest = _obs("MODEST", 21, ic.MIN_PERIODS, rng=np.random.default_rng(1), beta=0.1)
    alone = ic.profile_ic(modest, WINDOW)["tests"][0]
    assert alone["label"] == ic.LABEL_SIGNIFICANT and 0.02 < alone["p_value"] < 0.05

    rng = np.random.default_rng(77)
    same_horizon = modest + _obs("OTHER", 21, ic.MIN_PERIODS, rng=rng)
    other_horizon = []
    for p in range(38):
        other_horizon += _obs(f"LONG{p}", 63, ic.MIN_PERIODS, rng=rng)

    per_horizon = _by_profile(ic.profile_ic(same_horizon, WINDOW))["MODEST"]
    joint = ic.profile_ic(same_horizon + other_horizon, WINDOW)
    assert per_horizon["label"] == ic.LABEL_SIGNIFICANT
    assert joint["tested"] == 40
    assert _by_profile(joint)["MODEST"]["label"] == ic.LABEL_NOT_SIGNIFICANT
    assert _by_profile(joint)["MODEST"]["p_value"] == alone["p_value"], "same test, same p"


# ------------------------------------------------------------------ what counts as a score


def test_rows_from_the_default_ranker_order_are_not_counted_as_scores():
    """A row ordered by the ranker has no profile score. Reading its None as 0 would add a
    block of tied zeros to every list and invent an IC; it must be counted as unscored."""
    rows = []
    for k in range(3):
        decided = NOW - timedelta(days=60 + 31 * k)
        rows += [_row(f"S{i:02d}", decided, request=f"p-{k}", profile="size.mid", score=float(i))
                 for i in range(10)]
        rows += [_row(f"R{i:02d}", decided, request=f"r-{k}") for i in range(10)]
        # a profile id with no score (a written-before-migration row) is not a score either
        rows.append(_row("X00", decided, request=f"p-{k}", profile="size.mid", score=None))

    out = _report(rows)["profile_ic"]
    assert [t["profile"] for t in out["tests"]] == ["size.mid"]
    assert out["tests"][0]["names"] == 30 and out["unscored_rows"] == 33


def test_the_stored_verdict_row_carries_the_profile_that_ordered_it_and_its_unrounded_score():
    """Without the profile and the unrounded score on the row, no outcome can ever be joined to
    the number that ranked it, and Stage 6 has nothing to measure."""
    profiled = SimpleNamespace(refusal=None, order_by="profile_score",
                               profile=SimpleNamespace(id="size.mid"))
    ranker = SimpleNamespace(refusal=None, order_by="ranker",
                             profile=SimpleNamespace(id="default"))

    saved_profiled = _run_loop(profiled, scores=[1.234567891, 0.987654321])
    assert [r["profile_id"] for r in saved_profiled] == ["size.mid", "size.mid"]
    assert [r["profile_score"] for r in saved_profiled] == [1.234567891, 0.987654321]

    saved_ranker = _run_loop(ranker, scores=[None, None])
    assert {(r["profile_id"], r["profile_score"]) for r in saved_ranker} == {(None, None)}


def test_through_the_app_a_profile_ordered_query_is_stored_and_reported_by_the_route(
        api, _scripted):
    """Implemented is not wired: the production save path must record the profile and score,
    and GET /api/research/effect must report the Stage 6 table - today, honestly, as
    'cannot tell yet' because nothing has matured."""
    store = app_module.STATE["store"]
    before = len(store.research_verdicts)
    mid = api.post("/api/picks/filtered", json={"query": "top 10 mid tier companies"}).json()
    mid_rows = store.research_verdicts[before:]
    shown = {r["symbol"]: r["profile_score"] for r in mid["rows"]}

    profile = mid["pipeline"]["profile"]["id"]
    assert mid_rows and {r["profile_id"] for r in mid_rows} == {profile}
    assert all(isinstance(r["profile_score"], float) for r in mid_rows)
    assert all(round(r["profile_score"], 1) == shown[r["symbol"]]
               for r in mid_rows if r["symbol"] in shown), "stored unrounded, shown to 1 dp"

    middle = len(store.research_verdicts)
    # Pharma + hospitals span two sleeve groups, so the ranker orders it and no profile is stored.
    # (A single sector such as chemicals is profile-ordered since 2026-10-05.)
    api.post("/api/picks/filtered", json={"query": "top healthcare stocks"})
    sector_rows = store.research_verdicts[middle:]
    assert sector_rows and {(r["profile_id"], r["profile_score"]) for r in sector_rows} == {(None, None)}

    report = api.get("/api/research/effect").json()["profile_ic"]
    test = next(t for t in report["tests"] if t["profile"] == profile)
    assert test["label"] == ic.LABEL_CANNOT_TELL and test["mean_ic"] is None
    assert test["unmatured"] >= len(mid_rows)
    assert report["unscored_rows"] >= len(sector_rows) and report["discoveries"] == 0


# ------------------------------------------------------------------ helpers


@pytest.fixture(scope="module")
def api():
    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        email = "stage6@example.com"
        c.post("/api/auth/register", json={"email": email, "password": "Str0ng!Passphrase42"})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        c.headers["Authorization"] = "Bearer " + c.post(
            "/api/auth/login", json={"email": email, "password": "Str0ng!Passphrase42"}
        ).json()["access_token"]
        yield c


@pytest.fixture
def _scripted(monkeypatch):
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: _ApproveAll())
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()


class _ApproveAll:
    async def judge(self, candidate, reading_text, questions=()):
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="ok")


NOW = datetime(2026, 9, 29, tzinfo=timezone.utc)


class _Adapter:
    """540 business days per symbol, each on its own constant drift (so it has a history)."""

    def history(self, symbol, days):
        idx = pd.bdate_range(end=pd.Timestamp(NOW - timedelta(days=1)), periods=540, tz="UTC")
        drift = 0.0005 * (int(symbol[1:]) - 5) if symbol[1:].isdigit() else 0.0
        return pd.DataFrame({"close": 100 * np.cumprod(np.full(len(idx), 1 + drift))}, index=idx)


def _row(symbol, decided, request="r1", profile=None, score=None, verdict="approve"):
    return {"request_id": request, "symbol": symbol, "algo_rank": 1, "probability": 0.6,
            "action": "WATCH", "verdict": verdict, "summary": "", "concerns": [], "uncited": [],
            "model": "m", "prompt_version": "v", "reading": "x", "reading_text": "x",
            "decided_at": decided.isoformat(), "cached": False,
            "profile_id": profile, "profile_score": score}


def _report(rows):
    store = MemoryStore()
    store.research_verdicts = rows
    return asyncio.run(research_effect_report(store, _Adapter(), now=NOW))


def _run_loop(pipeline, scores):
    saved: list[dict] = []
    candidates = [Candidate(symbol=f"C{i}", name=f"C{i}", sector="Chemicals", algo_rank=i + 1,
                            probability=0.5, action="ACCUMULATE", profile_score=s)
                  for i, s in enumerate(scores)]

    async def read(text):
        return SimpleNamespace(signature="sig", read_as="Chemicals")

    async def resolve(reading):
        return Eligible(symbols=[c.symbol for c in candidates])

    async def rank(symbols, pipeline=None):
        return RankOutcome(candidates=list(candidates))

    async def research(candidate, reading):
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="fine")

    async def save(rows):
        saved.extend(rows)

    async def closest(reading):
        return None

    deps = Deps(read=read, resolve=resolve, closest=closest, rank=rank, research=research,
                cache=VerdictCache(), save_verdicts=save, route=lambda reading: pipeline,
                rank_pipeline=rank)
    asyncio.run(run_filtered_top("q", deps, FilteredTopConfig(target=2, spare=0)))
    return saved


@pytest.fixture(autouse=True)
def _no_warnings_from_empty_means():
    with np.errstate(all="ignore"):
        yield

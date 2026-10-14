"""Bootstrap rank range (H27): a clear leader is narrow, a near-tie is wide, noise is wide, and it is
reproducible."""

from __future__ import annotations

import time

import numpy as np

from alphadesk.algo import profiles as P

FEATS = {"a": P.Feature("a", True), "b": P.Feature("b", True)}
PROFILE = P.Profile("t", {"s": 1.0}, source="test")
SPEC = {"s": {"a": 0.5, "b": 0.5}}


def _ranges(raw, **kw):
    return P.rank_ranges(PROFILE, raw, {s: "X" for s in raw}, lambda s: SPEC, features=FEATS, **kw)


def _set(n, rng):
    return {f"N{i:02d}": {"a": float(rng.normal()), "b": float(rng.normal())} for i in range(n)}


def test_a_clear_leader_has_a_narrow_range_and_a_near_tie_a_wide_one():
    rng = np.random.default_rng(0)
    raw = _set(30, rng)
    raw["LEAD"] = {"a": 6.0, "b": 6.0}                       # far ahead on both measures
    raw["TIE1"] = {"a": 0.01, "b": 0.0}                      # two names in the middle of the pack,
    raw["TIE2"] = {"a": 0.0, "b": 0.01}                      # a hair apart
    r = _ranges(raw)
    # Not (1, 1): with 20+ names rule 4 winsorises at the 97.5th percentile, which in some resamples
    # clips the leader to exactly the runner-up's values - a tie the range must (and does) show.
    assert r["LEAD"][0] == 1 and r["LEAD"][1] <= 2
    lo1, hi1 = r["TIE1"]
    assert hi1 - lo1 >= 5 and lo1 <= 16 <= hi1                # "middle, give or take" - not a point


def test_the_null_identical_names_could_be_anywhere():
    """Nothing separates them, so every range must be the whole set. (Ranking by 'how many score
    above me' alone would hand every one of them a confident rank 1.)"""
    raw = {f"N{i:02d}": {"a": 1.0, "b": 2.0} for i in range(20)}
    assert set(_ranges(raw).values()) == {(1, 20)}
    half = {**raw, **{f"M{i:02d}": {"a": 5.0, "b": 5.0} for i in range(20)}}
    r = _ranges(half)                                         # two tied blocks of 20 in 40
    assert all(lo <= 2 and hi >= 19 for s, (lo, hi) in r.items() if s.startswith("M"))
    assert all(lo <= 22 and hi == 40 for s, (lo, hi) in r.items() if s.startswith("N"))


def test_it_is_reproducible_and_bounded():
    raw = _set(25, np.random.default_rng(3))
    a, b = _ranges(raw), _ranges(raw)
    assert a == b
    assert all(1 <= lo <= hi <= 25 for lo, hi in a.values())
    assert _ranges({"ONLY": {"a": 1.0, "b": 1.0}}) == {}       # one name: no ranking, no range


def test_a_name_not_ranked_in_enough_draws_gets_no_range():
    """The refusal: with most of its measures missing a name is never ranked, so it has no range
    (not a range of 'last')."""
    raw = _set(25, np.random.default_rng(4))
    raw["HOLE"] = {"a": None, "b": None}
    assert "HOLE" not in _ranges(raw)


def test_it_is_fast_enough_for_a_request():
    raw = _set(60, np.random.default_rng(5))
    t0 = time.perf_counter()
    _ranges(raw)
    assert time.perf_counter() - t0 < 10.0

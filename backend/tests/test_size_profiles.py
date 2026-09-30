"""Size-band profiles and their gates (QUERY_ROUTING §5.7.1, H5b).

'Top 10 mid tier' should be ranked the way mid caps are judged, and a small cap must clear a junk
gate that a large cap does not. The gate's honesty rule is the important part: a small cap whose
books cannot be checked is an "insufficient data" row, never a pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from alphadesk.algo import profiles as P
from alphadesk.algo import size_profiles as S


def test_each_band_has_a_proper_distinct_profile():
    seen = set()
    for band in ("large", "mid", "small"):
        profile = S.SIZE_PROFILES[band]
        assert abs(sum(profile.weights.values()) - 1.0) < 1e-9
        assert profile.source, "a declared prior must say where it comes from"
        seen.add(tuple(sorted(profile.weights.items())))
    assert len(seen) == 3
    assert S.SIZE_PROFILES["small"].weights["quality"] > S.SIZE_PROFILES["large"].weights["quality"]
    assert S.SIZE_PROFILES["mid"].weights["growth"] > S.SIZE_PROFILES["large"].weights["growth"]


def test_the_mid_profile_orders_by_its_own_score_not_the_defaults():
    """The headline failure (H1): a profile that changes the weights but produces today's order."""
    rng = np.random.default_rng(3)
    raw = {f"S{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(60)}
    sectors = {s: "X" for s in raw}

    def order(profile):
        res = P.score_profile(profile, raw, sectors, P.default_sleeves, features=P.FEATURES)
        return res.order

    mid, default, large = order(S.SIZE_PROFILES["mid"]), order(P.DEFAULT_PROFILE), order(S.SIZE_PROFILES["large"])
    assert mid != default and mid != large
    growth = np.array([raw[s]["rev_growth_yoy"] for s in sorted(raw)])
    ranks = lambda o: np.array([o.index(s) for s in sorted(raw)])          # noqa: E731
    # lower index = better; mid weights growth 0.30 vs default 0.20 and large 0.10
    assert np.corrcoef(ranks(mid), growth)[0, 1] < np.corrcoef(ranks(large), growth)[0, 1]


CLEAN = dict(illiquidity_percentile=30.0, beneish_m=-2.5, altman_z=3.0, promoter_pledge=1.0)


def test_a_large_cap_has_no_extra_gate():
    assert S.size_gate("large", dict(CLEAN, illiquidity_percentile=99.0, beneish_m=None,
                                     altman_z=None, promoter_pledge=80.0)).status == "pass"


def test_a_mid_cap_that_is_too_illiquid_is_avoided_and_one_we_cannot_measure_is_insufficient():
    assert S.size_gate("mid", CLEAN).status == "pass"
    v = S.size_gate("mid", dict(CLEAN, illiquidity_percentile=85.0))
    assert v.status == "avoid" and "liquid" in v.reasons[0]
    assert S.size_gate("mid", dict(CLEAN, illiquidity_percentile=70.0)).status == "pass"     # boundary
    assert S.size_gate("mid", dict(CLEAN, illiquidity_percentile=None)).status == "insufficient"


def test_a_small_cap_whose_books_cannot_be_checked_is_insufficient_data_not_a_pass():
    """Beneish and Altman must BOTH be measurable. Unmeasured is not clean - a missing filing was
    once read as a bankruptcy call in this repo; the opposite mistake here would call it safe."""
    assert S.size_gate("small", CLEAN).status == "pass"
    for missing in ("beneish_m", "altman_z"):
        v = S.size_gate("small", dict(CLEAN, **{missing: None}))
        assert v.status == "insufficient" and missing.split("_")[0] in v.reasons[0].lower()


def test_a_small_cap_with_heavy_pledge_or_thin_liquidity_is_avoided_with_the_reason():
    pledged = S.size_gate("small", dict(CLEAN, promoter_pledge=30.0))
    assert pledged.status == "avoid" and "pledge" in pledged.reasons[0] and "30" in pledged.reasons[0]
    assert S.size_gate("small", dict(CLEAN, promoter_pledge=25.0)).status == "pass"          # boundary
    illiquid = S.size_gate("small", dict(CLEAN, illiquidity_percentile=60.0))
    assert illiquid.status == "avoid" and "liquid" in illiquid.reasons[0]


def test_an_undisclosed_pledge_is_a_flag_not_a_veto_and_not_a_zero():
    v = S.size_gate("small", dict(CLEAN, promoter_pledge=None))
    assert v.status == "pass" and any("pledge" in f and "not disclosed" in f for f in v.flags)


def test_an_unknown_band_is_refused():
    with pytest.raises(KeyError):
        S.size_gate("giant", CLEAN)

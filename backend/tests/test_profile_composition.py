"""Default, tilt and horizon profiles, and the feature layer under them (H5a).

What can break and would matter: a tilt that does not tilt; weights that do not sum to 1 (a silent
rescaling of every score); a feature that quietly turns a missing figure into a plausible number; a
profile that manufactures signal from noise; and a query word that becomes the wrong kind of filter.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import ic as ic_module
from alphadesk.algo import profiles as P
from alphadesk.compute.indicators import compute_all, latest_indicator_set
from alphadesk.domain import concepts
from alphadesk.services import query_reader as qr

TILTS = sorted(concepts.TILT_WEIGHTS)
UNIVERSE = get_adapter("mock", 502).universe()


def _all_profiles():
    out = [P.DEFAULT_PROFILE]
    out += [P.build_profile(None, [t]) for t in TILTS]
    out += [P.build_profile(None, ["tilt.value", "tilt.quality"])]
    out += [P.build_profile(None, [], h) for h in ("positional", "long")]
    out += [P.build_profile(None, ["tilt.growth"], "long")]
    return out


@pytest.mark.parametrize("profile", _all_profiles(), ids=lambda p: p.id)
def test_every_profile_is_a_proper_weighting(profile):
    """Weights that sum to 0.9 or 1.2 rescale every score in the list without anyone noticing."""
    assert abs(sum(profile.weights.values()) - 1.0) < 1e-9
    assert all(w >= 0 for w in profile.weights.values())
    assert set(profile.weights) <= set(P.DEFAULT_SLEEVES)


def test_two_tilts_are_averaged_and_a_tilt_on_a_preset_base_is_blended_with_it():
    both = P.tilt_weights(["tilt.value", "tilt.quality"])
    assert abs(both["value"] - (0.5 + 0.2) / 2) < 1e-9 and abs(both["quality"] - (0.3 + 0.6) / 2) < 1e-9
    base = P.Profile("size.mid", {"growth": 0.3, "quality": 0.3, "momentum": 0.2, "value": 0.1,
                                  "low_vol": 0.1}, source="test")
    mixed = P.build_profile(base, ["tilt.value"])
    assert abs(mixed.weights["value"] - (0.5 * 0.1 + 0.5 * 0.5)) < 1e-9
    with pytest.raises(ValueError):
        P.tilt_weights(["tilt.value", "tilt.quality", "tilt.growth"])


def test_a_long_horizon_leans_away_from_momentum_and_intraday_is_refused():
    swing = P.build_profile().weights
    long_ = P.build_profile(None, [], "long").weights
    assert long_["momentum"] < swing["momentum"] and long_["quality"] > swing["quality"]
    with pytest.raises(ValueError):
        P.apply_horizon(swing, "intraday")


def _panel(n=60, seed=5):
    rng = np.random.default_rng(seed)
    raw = {f"S{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(n)}
    return raw, {s: "X" for s in raw}


def _score(profile, raw, sectors):
    return P.score_profile(profile, raw, sectors, P.default_sleeves, features=P.FEATURES)


def test_a_tilt_actually_tilts_growth_favours_growth_and_momentum_favours_momentum():
    """The headline failure: profiles that differ on paper and produce the same list."""
    raw, sectors = _panel()
    growth = _score(P.build_profile(None, ["tilt.growth"]), raw, sectors).scores
    momentum = _score(P.build_profile(None, ["tilt.momentum"]), raw, sectors).scores
    syms = sorted(raw)
    g_feat = np.array([raw[s]["rev_growth_yoy"] for s in syms])
    m_feat = np.array([raw[s]["rel_strength"] for s in syms])
    g_score = np.array([growth[s].score for s in syms])
    m_score = np.array([momentum[s].score for s in syms])
    assert np.corrcoef(g_score, g_feat)[0, 1] > np.corrcoef(g_score, m_feat)[0, 1]
    assert np.corrcoef(m_score, m_feat)[0, 1] > np.corrcoef(m_score, g_feat)[0, 1]


def test_features_keep_missing_as_none_never_a_default():
    """Yahoo has no ROCE and often no growth figure; the old factor code filled 15.0 and 8.0."""
    ind = {"AAA": type("I", (), {"rel_strength": 0.1, "dist_from_52w_high": -0.05, "realised_vol": 0.2})()}
    out = P.raw_features(ind, {"AAA": {"pe": None, "roce": None, "debt_equity": 0.0}}, {})["AAA"]
    assert out["pe"] is None and out["roce"] is None and out["rev_growth_yoy"] is None
    assert out["gross_profitability"] is None
    assert out["debt_equity"] == 0.0            # a real zero (no debt) stays a zero
    assert out["rel_strength"] == 0.1


def test_rule1_features_are_a_pure_function_of_what_they_are_handed():
    """Point in time holds by construction here: the feature layer takes indicators and statements
    that the caller built from history up to the run's as_of, and reads no clock, no file and no
    network. The same inputs give the same output and the inputs are not changed. (Slicing history
    at as_of is the caller's job and is covered by the backtest's own look-ahead tests.)"""
    import copy

    adapter = get_adapter("mock", 502)
    frame = adapter.history("RELIANCE", 300)
    ind = latest_indicator_set("RELIANCE", compute_all(frame))
    fund = {"RELIANCE": adapter.fundamentals("RELIANCE")}
    before = copy.deepcopy(fund)
    first = P.raw_features({"RELIANCE": ind}, fund, {})
    second = P.raw_features({"RELIANCE": ind}, fund, {})
    assert first == second and fund == before
    # Bars appended AFTER the cut change the features only if the caller hands them over.
    assert P.raw_features({"RELIANCE": latest_indicator_set("RELIANCE", compute_all(frame.iloc[:250]))}, fund, {}) != first


@pytest.mark.parametrize("profile", _all_profiles(), ids=lambda p: p.id)
def test_the_null_no_profile_finds_signal_in_noise(profile):
    """Random features, random forward returns: the mean rank IC is about zero and about 5% of trials
    look significant at 5%. A profile that fails this manufactures signal from arithmetic."""
    rng = np.random.default_rng(23)
    ics, hits, trials, n = [], 0, 150, 45
    for _ in range(trials):
        raw = {f"S{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(n)}
        res = _score(profile, raw, {s: "X" for s in raw})
        fwd = rng.normal(size=n)
        ic = ic_module.information_coefficient(
            np.array([res.scores[s].score for s in sorted(raw)]), fwd)
        ics.append(ic)
        t = ic * np.sqrt((n - 2) / (1 - ic * ic))
        hits += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    # 4.5 standard errors of a mean of `trials` rank correlations on `n` names.
    assert abs(np.mean(ics)) < 4.5 / np.sqrt(n - 1) / np.sqrt(trials)
    assert hits / trials < 0.12


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


def test_growth_cheap_quality_and_momentum_words_are_tilts_not_one_sided_filters():
    """'momentum stocks' used to become 'return_6m in the top half', and 'quality' meant LOWEST roce."""
    assert _read("momentum stocks").filters.tilts == ["tilt.momentum"]
    r = _read("cheap quality stocks")
    assert r.filters.tilts == ["tilt.value", "tilt.quality"] and not r.intent.constraints
    assert _read("value stocks").filters.tilts == ["tilt.value"]


def test_a_number_keeps_the_word_a_constraint():
    r = _read("IT with revenue growth above 20")
    assert r.filters.tilts == [] and [c.describe() for c in r.intent.constraints] == ["rev growth yoy ≥ 20"]
    r = _read("high growth IT under 30 PE")
    assert r.filters.tilts == ["tilt.growth"] and [c.describe() for c in r.intent.constraints] == ["pe ≤ 30"]


def test_a_third_tilt_is_reported_not_silently_used():
    r = _read("growth value momentum quality stocks")
    assert len(r.filters.tilts) == 2
    assert any("at most 2 tilts" in note for note in r.ignored)

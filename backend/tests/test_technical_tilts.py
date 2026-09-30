"""tilt.contrarian and tilt.breakout (QUERY_ROUTING §5.4, H17).

What can break and would matter: a contrarian screen that calls noise "mean-reverting" and buys it
(the Hurst lesson: the textbook bands labelled 53% of random walks, and the band this repo shipped
as corrected still labels 8.5% of 400-bar walks, and 29% of 100-bar ones, because the estimator is
biased low); a profile that finds signal in random walks; an unmeasurable reading turned into a
confident 0; a breakout confirmed at ADX 22 when the rule says above it; and a short-term signal
steering a long-term answer.
"""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pandas as pd
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import ic as ic_module
from alphadesk.algo import profiles as P
from alphadesk.algo import signals as sg
from alphadesk.algo import technical_tilts as T
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

UNIVERSE = get_adapter("mock", 502).universe()


def _walk(n: int, rng, vol: float = 0.015) -> pd.Series:
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0, vol, n))))


def _ohlcv(close: np.ndarray, rng, volume: np.ndarray | None = None) -> pd.DataFrame:
    n = len(close)
    spread = np.abs(rng.normal(0, 0.006, n))
    frame = pd.DataFrame({
        "open": close * (1 + rng.normal(0, 0.003, n)), "high": close * (1 + spread),
        "low": close * (1 - spread), "close": close,
        "volume": volume if volume is not None else rng.lognormal(12, 0.5, n)},
        index=pd.date_range("2024-01-01", periods=n, freq="B"))
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return frame


# ------------------------------------------------------------------------------------ the null


@pytest.mark.parametrize("n", [250, 400])
def test_on_random_walks_the_contrarian_tilt_rarely_claims_mean_reversion(n):
    """The headline failure: a contrarian list full of names that only LOOK mean-reverting. The
    test is calibrated to the estimator's own null (its 2.5% lower quantile), so on random walks
    about 2.5% may be claimed; the bound is that rate plus four binomial standard errors.
    Measured: 2.8% at 250 bars, 2.5% at 400 (the uncorrected band: 11% and 8.5%)."""
    rng = np.random.default_rng(4242 + n)
    trials, alpha = 600, 0.025
    claimed = measured_zero = 0
    for _ in range(trials):
        close = _walk(n, rng)
        value = T.expected_reversion(close)
        assert value is not None, "a 250+ bar random walk is measurable"
        claimed += value != 0.0
        measured_zero += value == 0.0
    bound = alpha + 4 * math.sqrt(alpha * (1 - alpha) / trials)
    assert claimed / trials < bound, f"{claimed}/{trials} random walks claimed as mean-reverting"
    assert measured_zero + claimed == trials


def test_without_the_hurst_test_a_half_life_is_found_in_almost_every_random_walk():
    """Why the Hurst test comes first: the half-life regression is biased towards reversion and
    returns a finite half-life for ~95% of random walks. Ranking on it alone would be ranking on
    that bias."""
    rng = np.random.default_rng(77)
    found = sum(sg.mean_reversion_half_life(_walk(400, rng)) is not None for _ in range(200))
    assert found / 200 > 0.8


def test_a_real_mean_reverting_series_is_found_and_its_reversion_points_back_to_the_mean():
    """The other half of calibration: a test that never fires is also useless. An OU process
    pulling back 25% a day is found every time, and the expected move points toward the mean."""
    found = 0
    for seed in range(60):
        rng = np.random.default_rng(900 + seed)
        values = [100.0]
        for _ in range(399):
            values.append(values[-1] + 0.25 * (100 - values[-1]) + rng.normal(0, 1.0))
        close = pd.Series(values)
        value = T.expected_reversion(close)
        if value:
            found += 1
            assert math.copysign(1, value) == -math.copysign(1, close.iloc[-1] - close.mean())
    assert found / 60 >= 0.9


def _null_panel(rng, names: int, bars: int = 400, horizon: int = T.REVERSION_HORIZON_BARS):
    raw, forward = {}, {}
    for i in range(names):
        steps = rng.normal(0.0, 0.015, bars + horizon)
        close = 100 * np.exp(np.cumsum(steps))
        frame = _ohlcv(close[:bars], rng)
        symbol = f"S{i:02d}"
        raw[symbol] = {f: float(rng.normal()) for f in P.FEATURES}   # other sleeves: noise
        raw[symbol].update(T.technical_features(frame))
        forward[symbol] = close[-1] / close[bars - 1] - 1
    return raw, forward


def test_the_null_neither_technical_tilt_finds_signal_in_random_walks():
    """Features computed from real OHLCV random walks, forward returns from the same walk's
    future: nothing is predictable, so the mean rank IC must be ~0 and ~5% of trials 'significant'.
    A failure here means the arithmetic (or a look-ahead) manufactures signal."""
    rng = np.random.default_rng(31)
    profiles = [P.build_profile(None, ["tilt.contrarian"]), P.build_profile(None, ["tilt.breakout"])]
    ics = {p.id: [] for p in profiles}
    hits = {p.id: 0 for p in profiles}
    trials, n = 60, 30
    for _ in range(trials):
        raw, forward = _null_panel(rng, n)
        syms = sorted(raw)
        fwd = np.array([forward[s] for s in syms])
        for profile in profiles:
            res = P.score_profile(profile, raw, {s: "X" for s in syms}, P.default_sleeves,
                                  features=P.FEATURES)
            assert not res.dropped_features, res.dropped_features
            ic = ic_module.information_coefficient(np.array([res.scores[s].score for s in syms]), fwd)
            ics[profile.id].append(ic)
            t = ic * np.sqrt((n - 2) / (1 - ic * ic))
            hits[profile.id] += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    for pid in ics:
        assert abs(np.mean(ics[pid])) < 4.5 / np.sqrt(n - 1) / np.sqrt(trials), pid
        assert hits[pid] / trials < 0.15, pid


# ------------------------------------------------------------------------------ boundaries


@pytest.mark.parametrize("adx,expected", [(22.0, 0.0), (22.0001, 1.0), (21.9, 0.0), (35.0, 1.0)])
def test_adx_22_is_not_a_trend_and_just_above_it_is(monkeypatch, adx, expected):
    """§5.4 says ADX > 22. At exactly 22 the breakout is not confirmed."""
    frame = _ohlcv(np.linspace(100, 110, 80), np.random.default_rng(0))
    monkeypatch.setattr(T.indicators, "adx", lambda f, period=14: pd.Series(adx, index=f.index))
    assert T.adx_trend_confirmed(frame) == expected


def test_a_close_through_resistance_on_volume_scores_above_one_stuck_under_it():
    """The order the tilt exists to produce: a name through its range top on heavy volume ranks
    above one still under it, and a close far past the level is not scored as a better breakout."""
    rng = np.random.default_rng(3)
    base = 100 + 5 * np.sin(np.arange(140) / 5.0)
    broke = np.concatenate([base, np.linspace(base[-1], 125, 10)])
    stuck = np.concatenate([base, np.linspace(base[-1], 100, 10)])
    volume = np.full(150, 1e6)
    heavy = volume.copy()
    heavy[-1] = 3e6
    out = T.breakout_features(_ohlcv(broke, rng, heavy))
    under = T.breakout_features(_ohlcv(stuck, rng, volume))
    assert out["resistance_gap_atr"] == T.BREAKOUT_EXTENSION_CAP_ATR
    assert under["resistance_gap_atr"] < 0
    assert out["volume_ratio"] > 2 and under["volume_ratio"] == pytest.approx(1.0)


# -------------------------------------------------------------------------- the refusal


def test_what_cannot_be_measured_is_none_never_zero():
    """0.0 reads as 'measured, found nothing'. Too short a history, no volume, zero volume or a
    flat line are 'not measured'."""
    rng = np.random.default_rng(1)
    short = _ohlcv(_walk(50, rng).to_numpy(), rng)
    feats = T.technical_features(short)
    assert feats["expected_reversion"] is None            # under 100 bars: the null spans everything
    assert feats["resistance_gap_atr"] is None
    assert feats["rsi14"] is not None and feats["adx_trend_confirmed"] is not None
    assert T.technical_features(short.head(20))["adx_trend_confirmed"] is None
    assert T.rsi_last(short["close"].head(10)) is None
    no_volume = _ohlcv(_walk(300, rng).to_numpy(), rng).drop(columns="volume")
    assert T.volume_ratio(no_volume) is None
    dead = _ohlcv(_walk(300, rng).to_numpy(), rng, np.zeros(300))
    assert T.volume_ratio(dead) is None
    assert T.expected_reversion(pd.Series(np.full(300, 100.0))) is None
    assert sg.mean_reversion_established(None, 400) is None
    assert sg.mean_reversion_established(0.01, 99) is None


# ------------------------------------------------------------------------- the router


def _route(text: str) -> R.Pipeline:
    reading = asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))
    return R.route(reading.plan, R.DataAvailability(frozenset({"sector"})))


@pytest.mark.parametrize("text,tilt", [("oversold auto stocks for the long term", "tilt.contrarian"),
                                       ("breakout stocks for retirement", "tilt.breakout")])
def test_a_technical_tilt_is_dropped_under_a_long_horizon_and_says_why(text, tilt):
    """A 10-day reversion or a range breakout says nothing about the next five years; letting it
    order a long-term list would be a short-term trade labelled as an investment."""
    p = _route(text)
    assert p.horizon == "long" and p.tilts == ()
    reasons = [i["why"] for i in p.ignored if i["text"] == tilt]
    assert reasons and "short-term signal" in reasons[0]
    assert "reversion" not in p.profile.weights and "breakout" not in p.profile.weights


def test_the_same_tilt_on_a_swing_horizon_orders_the_list():
    p = _route("oversold auto stocks")
    assert p.tilts == ("tilt.contrarian",) and p.order_by == "profile_score"
    assert p.profile.weights["reversion"] == pytest.approx(0.60)
    assert p.research_questions, "the contrarian tilt asks why the price fell"
    p = _route("stocks near highs")
    assert p.tilts == ("tilt.breakout",) and p.profile.weights["breakout"] == pytest.approx(0.60)

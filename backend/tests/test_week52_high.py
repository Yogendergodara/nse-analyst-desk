"""52-week-high proximity (H25, N5; George & Hwang 2004): the formula, the full year, the null."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphadesk.compute import indicators as ind


def _frame(close: np.ndarray) -> pd.DataFrame:
    idx = pd.bdate_range("2023-01-02", periods=len(close))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": np.full(len(close), 1e6)}, index=idx)


def _latest(close: np.ndarray):
    return ind.latest_indicator_set("T", ind.compute_all(_frame(close)))


def test_it_is_the_published_ratio_over_exactly_252_sessions():
    """George & Hwang: P / (highest price over the past 12 months). Stored as 100 x (P/H - 1), which
    orders names identically. A high 253 sessions ago is outside the year and must not count."""
    rng = np.random.default_rng(0)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, 400))
    close[400 - 253] = close.max() * 2                      # a spike just outside the window
    got = _latest(close).dist_from_52w_high
    h = close[-252:].max()
    assert got == 100 * (close[-1] / h - 1)
    close[400 - 252] = close.max() * 2                      # now just inside it
    assert _latest(close).dist_from_52w_high == 100 * (close[-1] / close[400 - 252] - 1)


def test_at_the_high_it_reads_zero_and_it_is_never_positive():
    close = np.linspace(50, 100, 300)
    assert _latest(close).dist_from_52w_high == 0.0
    rng = np.random.default_rng(1)
    walk = ind.compute_all(_frame(100 * np.cumprod(1 + rng.normal(0, 0.02, 400))))
    assert (walk["dist_from_52w_high"] <= 0).all()


def test_under_a_full_year_it_is_not_measured():
    """The refusal: with 200-251 sessions the rolling max is a high over less than a year. It used
    to be reported anyway (the gate was the 200-bar EMA's)."""
    close = np.linspace(100, 80, 260)
    assert _latest(close[:251]).dist_from_52w_high is None
    assert _latest(close[:252]).dist_from_52w_high is not None
    assert _latest(close[:251]).ema200 is not None           # the 200-bar fields are unaffected


def test_the_null_on_random_walks_it_predicts_nothing():
    """No momentum and no anchoring in the data, so nearness to the high must carry no information
    about the next month: mean rank IC over 60 cross-sections of 50 random walks within 3 SE of 0."""
    ics = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        paths = 100 * np.cumprod(1 + rng.normal(0, 0.02, (50, 300)), axis=1)
        dist = [_latest(p[:279]).dist_from_52w_high for p in paths]
        fwd = paths[:, 299] / paths[:, 278] - 1
        ics.append(float(np.corrcoef(pd.Series(dist).rank(), pd.Series(fwd).rank())[0, 1]))
    mean, se = np.mean(ics), np.std(ics, ddof=1) / np.sqrt(len(ics))
    assert abs(mean) < 3 * se

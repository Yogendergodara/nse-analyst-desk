"""Residual momentum (H24): the null that motivates it, the refusal, and the backtest wiring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphadesk.algo import residual_momentum as rm

N = 400


def _market(rng, drift=0.0012):
    return pd.Series(100 * np.cumprod(1 + rng.normal(drift, 0.01, N)))


def _stock(rng, market, beta, idio_drift=0.0, noise=0.015):
    m = market.pct_change().fillna(0).to_numpy()
    return pd.Series(50 * np.cumprod(1 + beta * m + idio_drift + rng.normal(0, noise, N)))


def _spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def test_the_null_in_a_rising_market_plain_momentum_is_beta_and_residual_momentum_is_not():
    """No stock has any trend of its own; the market rose. Plain 12-1 momentum then just sorts by
    beta (the crash risk the paper is about). Residual momentum must not: across 40 such stocks its
    rank correlation with beta must be near zero, pooled over 30 draws. (Measured: plain 0.36,
    sd 0.20 across draws; residual -0.004, sd 0.16. The bounds are about 3 standard errors.)"""
    plain_corr, resid_corr = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        market = _market(rng)
        betas = np.linspace(0.4, 1.8, 40)
        stocks = [_stock(rng, market, b) for b in betas]
        plain_corr.append(_spearman(betas, [rm.plain_momentum(s) for s in stocks]))
        resid_corr.append(_spearman(betas, [rm.residual_momentum(s, market) for s in stocks]))
    assert np.mean(plain_corr) > 0.25
    assert abs(np.mean(resid_corr)) < 0.1


def test_a_stock_with_its_own_trend_beats_a_trendless_one_in_a_falling_market():
    """The signal is a sum of ~252 residuals over their sd, so a trendless stock's score itself has
    a spread of about sqrt(252) ~ 16: compare draw by draw, not against the best of many."""
    wins = 0
    for seed in range(30):
        rng = np.random.default_rng(100 + seed)
        market = _market(rng, drift=-0.0005)
        flat = rm.residual_momentum(_stock(rng, market, 1.0), market)
        trending = rm.residual_momentum(_stock(rng, market, 1.0, idio_drift=0.004), market)
        wins += trending > flat
    assert wins >= 28


def test_too_little_history_is_not_measured():
    """The refusal: under a year of returns before the skipped month there is no beta to remove."""
    rng = np.random.default_rng(1)
    market = _market(rng)
    stock = _stock(rng, market, 1.0)
    assert rm.residual_momentum(stock.tail(200), market.tail(200)) is None
    assert rm.plain_momentum(stock.tail(200)) is None
    assert rm.residual_momentum(stock, None) is None
    flat = pd.Series(np.full(N, 100.0))
    assert rm.residual_momentum(stock, flat) is None          # the market never moved

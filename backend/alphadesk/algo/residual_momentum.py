"""Residual momentum (H24, N3): momentum of the part of a stock's return the market does not explain.

Blitz, Huij & Martens (2011), "Residual momentum", Journal of Empirical Finance 18(3):506-521.
Plain momentum ranks a high-beta stock first whenever the market rose, then crashes with it when the
market turns. Residual momentum removes the market first:

1. regress the stock's returns on the market's over an estimation window, giving alpha and beta;
2. take the residuals (return - alpha - beta x market) over the formation window, the 12 months
   that end one month ago (the last month is skipped, as for plain 12-1 momentum);
3. the signal is their sum divided by their standard deviation, so a volatile stock's noise does not
   pass for a strong trend.

**Deviations from the paper** (said, not hidden):

* market model only: the paper regresses on the three Fama-French factors, and no feed carries
  Indian size and value factor returns;
* daily returns, not monthly: the feeds hold about 400 sessions, and 18 monthly points would give
  a beta too noisy to subtract; the daily analogue estimates beta over every session up to the skip;
* the estimation window is the history available up to the skip (at least `ESTIMATION_MIN`
  sessions), not the paper's 36 months;
* the residual is return - beta x market, keeping the intercept. With an estimation window barely
  longer than the formation window, subtracting the fitted alpha would remove most of the very drift
  the signal is meant to measure (the residuals of a regression sum to zero over its own window);
  the paper's 36-month window is what keeps that from happening there.

It is measured in the backtest's factor panel next to plain momentum, so the IC report tests the two
together (with Benjamini-Hochberg). It does NOT replace momentum in any ranking sleeve: a new signal
replaces an old one only after it beats it on IC, and nothing here has been measured on real
forward returns long enough to say so.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

FORMATION = 252        # 12 months of sessions...
SKIP = 21              # ...ending one month ago
ESTIMATION_MIN = 252   # at least a year of returns to estimate beta from


def plain_momentum(close: pd.Series | None) -> float | None:
    """12-1 total return, the benchmark residual momentum is compared with. None if too short."""
    if close is None or len(close) < FORMATION + SKIP + 1:
        return None
    end, start = float(close.iloc[-SKIP - 1]), float(close.iloc[-SKIP - FORMATION - 1])
    if not (math.isfinite(end) and math.isfinite(start)) or start <= 0:
        return None
    return end / start - 1.0


def residual_momentum(close: pd.Series | None, bench: pd.Series | None) -> float | None:
    """Sum of the formation window's market-model residuals over their standard deviation. None when
    the history is too short to estimate beta and fill the formation window, or a series is flat."""
    if close is None or bench is None:
        return None
    r = pd.concat([close.pct_change(), bench.pct_change()], axis=1, join="inner").dropna()
    r = r.iloc[:-SKIP] if len(r) > SKIP else r.iloc[:0]
    if len(r) < max(ESTIMATION_MIN, FORMATION):
        return None
    y, x = r.iloc[:, 0].to_numpy(), r.iloc[:, 1].to_numpy()
    vx = float(np.var(x))
    if vx == 0:
        return None
    beta = float(np.cov(y, x, bias=True)[0, 1] / vx)
    resid = (y - beta * x)[-FORMATION:]
    sd = float(np.std(resid, ddof=1))
    if not math.isfinite(sd) or sd == 0:
        return None
    return float(resid.sum() / sd)

"""Volatility-scaled momentum weight (H26, N4).

Barroso & Santa-Clara (2015), "Momentum has its moments", J. Financial Economics 116(1):111-120;
Daniel & Moskowitz (2016), "Momentum crashes", JFE 122(2):221-247. Momentum's worst losses come in
bursts of high volatility of the momentum factor itself, and that volatility is predictable from its
recent past. So the momentum sleeve's weight is scaled by

    multiplier = target vol / recent vol of the momentum factor

and the profile's weights are then renormalised (`profiles.score_profile` rule 8), so they still
sum to 1: a turbulent momentum factor hands weight to the other sleeves.

The factor is built from the names being ranked (a filtered query's own set, not the market): it is
the spread the momentum sleeve bets on there, and it is noisier for a small set (a 14-name sector
has 4 names a leg). The momentum factor here is the one the sleeve ranks on: each `REBALANCE` sessions, the names are
sorted by their `FORMATION`-session return (the 63-day relative strength, which orders names the same
way, since the index return is common to all); the factor's daily return is the equal-weighted top
third minus the bottom third, held until the next rebalance.

**Deviations:** the paper targets a fixed 12% annual volatility for US WML; there is no Indian
equivalent, so the target is the factor's own realised volatility over all the history available
(at least `TARGET_MIN` daily returns), and "recent" is the last `RECENT` sessions (the paper's six
months). The multiplier is clipped to `BOUNDS`, a policy bound so that one calm or wild half-year
cannot zero momentum or let it dominate. Not fitted to any data.

On real Yahoo the cycle's history holds about 380 sessions, so about 318 days of factor returns:
enough for `TARGET_MIN`, with little margin. A name list with less history gets no scaling (None),
and the trace and the panel say so.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

FORMATION = 63
REBALANCE = 21
RECENT = 126
TARGET_MIN = 252
BOUNDS = (0.25, 2.0)
MIN_NAMES = 9            # three per leg at least


def factor_returns(closes: Mapping[str, pd.Series]) -> pd.Series:
    """Daily returns of the top-third minus bottom-third portfolio by FORMATION-session return.
    Empty when too few names have prices."""
    frame = pd.DataFrame({s: c for s, c in closes.items() if c is not None and len(c)}).sort_index()
    if frame.shape[1] < MIN_NAMES or len(frame) <= FORMATION + 1:
        return pd.Series(dtype=float)
    daily = frame.pct_change(fill_method=None)
    out: list[pd.Series] = []
    for start in range(FORMATION, len(frame) - 1, REBALANCE):
        past = frame.iloc[start] / frame.iloc[start - FORMATION] - 1.0
        past = past.dropna()
        if len(past) < MIN_NAMES:
            continue
        k = len(past) // 3
        ranked = past.sort_values()
        losers, winners = ranked.index[:k], ranked.index[-k:]
        hold = daily.iloc[start + 1: start + 1 + REBALANCE]
        out.append(hold[winners].mean(axis=1) - hold[losers].mean(axis=1))
    return pd.concat(out).dropna() if out else pd.Series(dtype=float)


def multiplier(wml: pd.Series) -> float | None:
    """target vol / recent vol, clipped. None when there is not enough factor history to say."""
    wml = wml.dropna()
    if len(wml) < max(TARGET_MIN, RECENT):
        return None
    target = float(wml.std(ddof=1))
    recent = float(wml.tail(RECENT).std(ddof=1))
    if not (math.isfinite(target) and math.isfinite(recent)) or recent == 0:
        return None
    return float(np.clip(target / recent, *BOUNDS))


def momentum_multiplier(closes: Mapping[str, pd.Series]) -> tuple[float | None, dict]:
    """The momentum sleeve's multiplier and what it was computed from, for the trace."""
    wml = factor_returns(closes)
    m = multiplier(wml)
    info = {"factor_days": int(len(wml)), "multiplier": m}
    if m is not None:
        info["recent_vol"] = float(wml.tail(RECENT).std(ddof=1) * math.sqrt(252))
        info["target_vol"] = float(wml.std(ddof=1) * math.sqrt(252))
    return m, info

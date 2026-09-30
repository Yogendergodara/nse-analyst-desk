"""Market regime classifier (spec ALG-4).

Computed, not guessed by a model. Regime gates the fusion weights, so it has to
be reproducible.
"""

from __future__ import annotations

import pandas as pd

from alphadesk.domain.types import Regime


def classify(index_df: pd.DataFrame, breadth_pct: float | None, vix: float) -> tuple[Regime, dict]:
    """Score three independent signals; the majority decides.

    breadth_pct — % of universe trading above its own 200-EMA
    vix         — India VIX level
    """
    close = index_df["close"]
    ema200 = close.ewm(span=200, adjust=False).mean()
    above_200 = float(close.iloc[-1]) > float(ema200.iloc[-1])
    slope_20 = float(close.iloc[-1] / close.iloc[-21] - 1) * 100 if len(close) > 21 else 0.0

    score = 0
    score += 1 if above_200 else -1
    if breadth_pct is not None:            # no vote when breadth could not be measured
        score += 1 if breadth_pct > 55 else (-1 if breadth_pct < 40 else 0)
    score += 1 if vix < 14 else (-1 if vix > 20 else 0)

    regime = Regime.RISK_ON if score >= 2 else Regime.RISK_OFF if score <= -2 else Regime.NEUTRAL

    return regime, {
        "index_above_200ema": above_200,
        "index_20d_change_pct": round(slope_20, 2),
        "breadth_pct": None if breadth_pct is None else round(breadth_pct, 1),
        "vix": round(vix, 2),
        "score": score,
    }

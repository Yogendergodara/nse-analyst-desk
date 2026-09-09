"""Chart pattern detection — pure geometry (spec ALG-3).

This is deliberately NOT an LLM job. Patterns are pivot structure plus arithmetic,
so they are deterministic, fast and testable. Handing a chart to a model to
"see" a head-and-shoulders is guesswork dressed up as analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphadesk.domain.types import Pattern


def find_pivots(series: pd.Series, left: int = 3, right: int = 3) -> tuple[list[int], list[int]]:
    """Indices of swing highs and lows confirmed by `right` bars on each side."""
    values = series.to_numpy()
    highs: list[int] = []
    lows: list[int] = []
    for i in range(left, len(values) - right):
        before = values[i - left : i]
        after = values[i + 1 : i + right + 1]
        if len(before) == 0 or len(after) == 0:
            continue
        # Strict on the left, permissive on the right — the conventional pivot
        # definition. Ties on a flat bottom resolve to its right edge instead of
        # being discarded entirely.
        if values[i] > before.max() and values[i] >= after.max():
            highs.append(i)
        if values[i] < before.min() and values[i] <= after.min():
            lows.append(i)
    return highs, lows


def support_resistance(df: pd.DataFrame, lookback: int = 120, tol: float = 0.015) -> dict:
    """Cluster recent pivots into levels; strength = number of touches."""
    window = df.tail(lookback)
    highs, lows = find_pivots(window["close"].reset_index(drop=True))
    closes = window["close"].to_numpy()
    levels: list[tuple[float, int]] = []

    for idx in highs + lows:
        price = float(closes[idx])
        for i, (lvl, count) in enumerate(levels):
            if abs(price - lvl) / lvl <= tol:
                levels[i] = ((lvl * count + price) / (count + 1), count + 1)
                break
        else:
            levels.append((price, 1))

    last = float(df["close"].iloc[-1])
    resistance = sorted([(p, c) for p, c in levels if p > last], key=lambda x: x[0])
    support = sorted([(p, c) for p, c in levels if p <= last], key=lambda x: -x[0])
    return {
        "support": [{"level": round(p, 2), "touches": c} for p, c in support[:3]],
        "resistance": [{"level": round(p, 2), "touches": c} for p, c in resistance[:3]],
    }


def detect(df: pd.DataFrame) -> list[Pattern]:
    """Detect the patterns we actually act on. Conservative by design."""
    if len(df) < 60:
        return []

    out: list[Pattern] = []
    close = df["close"]
    last = float(close.iloc[-1])
    vol_ratio = float(df["volume_ratio_20d"].iloc[-1]) if "volume_ratio_20d" in df else 1.0
    sr = support_resistance(df)

    # --- breakout: close above a clustered resistance on expanded volume
    for level in sr["resistance"][:1]:
        if last > level["level"] * 0.995 and vol_ratio > 1.5:
            out.append(
                Pattern(
                    name="breakout_confirmed" if vol_ratio > 2.0 else "breakout_attempt",
                    direction="bullish",
                    confidence=min(0.95, 0.5 + 0.15 * vol_ratio),
                    level=level["level"],
                )
            )

    # --- breakdown: the mirror image
    for level in sr["support"][:1]:
        if last < level["level"] * 1.005 and vol_ratio > 1.5:
            out.append(
                Pattern(
                    name="breakdown",
                    direction="bearish",
                    confidence=min(0.95, 0.5 + 0.15 * vol_ratio),
                    level=level["level"],
                )
            )

    window = close.tail(90).reset_index(drop=True)
    highs, lows = find_pivots(window)

    # --- double top / double bottom: two pivots within 2%, separated in time
    if len(highs) >= 2:
        a, b = window[highs[-2]], window[highs[-1]]
        if abs(a - b) / a < 0.02 and highs[-1] - highs[-2] > 8 and last < min(a, b):
            out.append(
                Pattern(name="double_top", direction="bearish", confidence=0.65, level=float(max(a, b)))
            )
    if len(lows) >= 2:
        a, b = window[lows[-2]], window[lows[-1]]
        if abs(a - b) / a < 0.02 and lows[-1] - lows[-2] > 8 and last > max(a, b):
            out.append(
                Pattern(
                    name="double_bottom", direction="bullish", confidence=0.65, level=float(min(a, b))
                )
            )

    # --- head and shoulders: three highs, middle highest, shoulders within 3%
    if len(highs) >= 3:
        left, head, right = window[highs[-3]], window[highs[-2]], window[highs[-1]]
        if head > left and head > right and abs(left - right) / left < 0.03:
            out.append(
                Pattern(name="head_and_shoulders", direction="bearish", confidence=0.6, level=float(head))
            )

    # --- flag: sharp advance then a tight, low-volume consolidation
    tail = close.tail(30)
    if len(tail) == 30:
        thrust = (tail.iloc[14] - tail.iloc[0]) / tail.iloc[0]
        consolidation = tail.tail(15)
        spread = (consolidation.max() - consolidation.min()) / consolidation.mean()
        if thrust > 0.08 and spread < 0.05:
            out.append(Pattern(name="bull_flag", direction="bullish", confidence=0.7, level=float(consolidation.max())))

    # --- volatility squeeze: Bollinger width at a multi-month low
    if "bb_upper" in df and "bb_lower" in df:
        width = ((df["bb_upper"] - df["bb_lower"]) / df["close"]).tail(120)
        if len(width) > 40 and float(width.iloc[-1]) <= float(np.nanpercentile(width, 10)):
            out.append(Pattern(name="volatility_squeeze", direction="bullish", confidence=0.55))

    return out

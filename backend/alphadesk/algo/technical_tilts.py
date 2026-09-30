"""Features of the two technical tilts, contrarian and breakout (QUERY_ROUTING §5.4, H17).

Both are short-term price signals (`Concept.technical`), so the router drops them under a long
horizon. Everything here is arithmetic on the price history up to the run's as_of, built from the
existing estimators; nothing is fitted and nothing reads a clock. A value that cannot be measured
is `None`, never 0.

**Contrarian** ("oversold", "beaten down", "mean reversion") - the `reversion` sleeve:

* `rsi14` - the 14-day RSI, lower is more oversold. A fact about the recent fall, not a forecast.
* `expected_reversion` - the percent move back towards the mean that an Ornstein-Uhlenbeck fit
  implies over `REVERSION_HORIZON_BARS`: ``-gap * (1 - 2 ** (-h / half_life))``. It is claimed only
  for a name whose Hurst exponent is below what a random walk of the same length produces 2.5% of
  the time (`signals.mean_reversion_established`). For a name that was measured and is NOT
  mean-reverting it is 0.0: measured, and no reversion found. The half-life alone cannot make that
  call: it finds a finite half-life on ~95% of random walks (the regression is biased towards
  reversion), which is why the Hurst test comes first.

**Breakout** ("breakout", "near highs") - the `breakout` sleeve:

* `resistance_gap_atr` - (close - level) / ATR, where the level is the nearest clustered resistance
  above the close (`patterns.support_resistance`), or the highest clustered level when the close is
  already above them all. Negative below the level; capped at `BREAKOUT_EXTENSION_CAP_ATR` above,
  because a close far past the level is a breakout that already happened, not a better one.
* `adx_trend_confirmed` - 1.0 when ADX(14) > 22, else 0.0. On pure random walks ADX exceeds 22
  about a third of the time (measured, H17), so it is a confirmation, never a signal on its own.
* `volume_ratio` - the last session's volume over the 20-session average.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alphadesk.algo import signals
from alphadesk.compute import indicators, patterns

# The swing horizon ("weeks"): two trading weeks. A declared horizon, not a fitted one.
REVERSION_HORIZON_BARS = 10
# QUERY_ROUTING §5.4: a breakout needs a trend with some strength behind it.
ADX_TREND_MIN = 22.0
BREAKOUT_EXTENSION_CAP_ATR = 1.0
RSI_PERIOD = 14
ADX_PERIOD = 14
VOLUME_WINDOW = 20
# support_resistance clusters pivots over its last 120 bars; with fewer than this there is no
# structure to speak of.
MIN_BARS_FOR_LEVELS = 60

SLEEVES = frozenset({"reversion", "breakout"})


def _finite(value: object) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def expected_reversion(close: pd.Series) -> float | None:
    """Percent reversion towards the mean expected over the swing horizon; see the module doc."""
    values = pd.Series(close).dropna().astype(float)
    established = signals.mean_reversion_established(signals.hurst_exponent(values), len(values))
    if established is None:
        return None
    if not established:
        return 0.0
    half_life = signals.mean_reversion_half_life(values)
    if half_life is None:           # the OU fit disagrees with the Hurst test: no reversion claimed
        return 0.0
    mean, last = float(values.mean()), float(values.iloc[-1])
    if mean <= 0 or last <= 0:
        return None
    gap = math.log(last / mean)
    return -100.0 * gap * (1.0 - 0.5 ** (REVERSION_HORIZON_BARS / half_life))


def rsi_last(close: pd.Series) -> float | None:
    values = pd.Series(close).dropna().astype(float)
    if len(values) < RSI_PERIOD + 1:
        return None
    return _finite(indicators.rsi(values, RSI_PERIOD).iloc[-1])


def contrarian_features(frame: pd.DataFrame) -> dict[str, float | None]:
    close = frame["close"] if "close" in frame else pd.Series(dtype=float)
    return {"expected_reversion": expected_reversion(close), "rsi14": rsi_last(close)}


def resistance_gap_atr(frame: pd.DataFrame) -> float | None:
    if len(frame) < MIN_BARS_FOR_LEVELS or not {"high", "low", "close"} <= set(frame.columns):
        return None
    atr = _finite(indicators.atr(frame, ADX_PERIOD).iloc[-1])
    last = _finite(frame["close"].iloc[-1])
    if atr is None or atr <= 0 or last is None:
        return None
    levels = patterns.support_resistance(frame)
    if levels["resistance"]:
        level = float(levels["resistance"][0]["level"])          # nearest above the close
    elif levels["support"]:
        level = max(float(lv["level"]) for lv in levels["support"])
    else:
        return None
    return min((last - level) / atr, BREAKOUT_EXTENSION_CAP_ATR)


def adx_trend_confirmed(frame: pd.DataFrame) -> float | None:
    """1.0 above ADX 22, 0.0 at or below it; None before the ADX has warmed up."""
    if len(frame) < 2 * ADX_PERIOD + 1 or not {"high", "low", "close"} <= set(frame.columns):
        return None
    value = _finite(indicators.adx(frame, ADX_PERIOD).iloc[-1])
    if value is None:
        return None
    return 1.0 if value > ADX_TREND_MIN else 0.0


def volume_ratio(frame: pd.DataFrame) -> float | None:
    if "volume" not in frame or len(frame) < VOLUME_WINDOW:
        return None
    window = pd.to_numeric(frame["volume"], errors="coerce").tail(VOLUME_WINDOW).to_numpy(float)
    if not np.all(np.isfinite(window)):
        return None
    average = float(window.mean())
    return None if average <= 0 else float(window[-1]) / average


def breakout_features(frame: pd.DataFrame) -> dict[str, float | None]:
    return {"resistance_gap_atr": resistance_gap_atr(frame),
            "adx_trend_confirmed": adx_trend_confirmed(frame),
            "volume_ratio": volume_ratio(frame)}


def technical_features(frame: pd.DataFrame) -> dict[str, float | None]:
    """Every feature of both technical sleeves, from one OHLCV history."""
    return {**contrarian_features(frame), **breakout_features(frame)}

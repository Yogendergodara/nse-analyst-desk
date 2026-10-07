"""Vectorised indicator engine. Deterministic, unit-tested, no LLM anywhere near it.

Every number the platform ever shows or reasons about originates here or in
algo/ — spec design law: "Algorithms produce every number."
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from alphadesk.domain.types import IndicatorSet


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - 100 / (1 + rs)

    # Zero average loss is not "neutral" — it is a run with no down moves at all,
    # which is RSI 100. Collapsing it to 50 would hide the strongest trends from
    # the screener, so handle the degenerate cases explicitly.
    no_loss = avg_loss <= 0
    out = out.mask(no_loss & (avg_gain > 0), 100.0)
    out = out.mask(no_loss & (avg_gain <= 0), 50.0)
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(df).ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False
    ).mean() / tr.replace(0.0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False
    ).mean() / tr.replace(0.0, np.nan)
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)


def bollinger(close: pd.Series, period: int = 20, mult: float = 2.0):
    mid = close.rolling(period, min_periods=1).mean()
    sd = close.rolling(period, min_periods=1).std().fillna(0.0)
    return mid + mult * sd, mid, mid - mult * sd


def vwap(df: pd.DataFrame, period: int = 20) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = (tp * df["volume"]).rolling(period, min_periods=1).sum()
    vol = df["volume"].rolling(period, min_periods=1).sum().replace(0, np.nan)
    return (pv / vol).fillna(df["close"])


def realised_vol(close: pd.Series, period: int = 20) -> pd.Series:
    """Annualised, in percent."""
    rets = np.log(close / close.shift(1))
    return (rets.rolling(period, min_periods=2).std() * np.sqrt(252) * 100).fillna(0.0)


def compute_all(df: pd.DataFrame, benchmark: pd.Series | None = None) -> pd.DataFrame:
    """Attach every indicator column to an OHLCV frame indexed by timestamp."""
    out = df.copy()
    close = out["close"]

    out["rsi14"] = rsi(close)
    line, sig, hist = macd(close)
    out["macd"], out["macd_signal"], out["macd_hist"] = line, sig, hist
    out["ema20"], out["ema50"], out["ema200"] = ema(close, 20), ema(close, 50), ema(close, 200)
    out["atr14"] = atr(out)
    out["adx14"] = adx(out)
    out["bb_upper"], out["bb_mid"], out["bb_lower"] = bollinger(close)
    out["vwap"] = vwap(out)
    out["realised_vol"] = realised_vol(close)

    vol_ma = out["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    out["volume_ratio_20d"] = (out["volume"] / vol_ma).fillna(1.0)

    # 100 x (P / H - 1), H the highest close of the last 252 sessions: George & Hwang's (2004)
    # 52-week-high ratio P/H, shifted and scaled (the same order). Only the last value is read, and
    # only with a full year of history (`latest_indicator_set`).
    high_52w = close.rolling(HIGH_52W_BARS, min_periods=1).max()
    out["dist_from_52w_high"] = ((close - high_52w) / high_52w * 100).fillna(0.0)

    if benchmark is not None and len(benchmark) == len(out):
        stock_ret = close.pct_change(63).fillna(0.0)
        bench_ret = benchmark.pct_change(63).fillna(0.0)
        out["rel_strength"] = (stock_ret - bench_ret) * 100
    else:
        out["rel_strength"] = close.pct_change(63).fillna(0.0) * 100

    return out


# The 200-day average needs 200 bars; the 63-bar relative strength needs 64. Below EMA200_MIN_BARS
# those two fields that need a full year are None rather than computed from what exists.
EMA200_MIN_BARS = 200
SHORT_HISTORY_MIN_BARS = 64
# George & Hwang's 52-week high is the highest close over the last 12 months: 252 sessions. Between
# 200 and 251 bars the rolling max would be a high over less than a year, so it is not measured.
HIGH_52W_BARS = 252


def short_history_indicator_set(symbol: str, df: pd.DataFrame) -> IndicatorSet:
    """The indicator snapshot for a recent listing. `ema200` and `dist_from_52w_high` are None
    (never back-filled); everything that fits in the available bars is measured as usual."""
    if len(df) < SHORT_HISTORY_MIN_BARS:
        raise ValueError(f"{symbol}: {len(df)} bars, need {SHORT_HISTORY_MIN_BARS} for any indicator set")
    return latest_indicator_set(symbol, df)


def breadth_above_200(sets) -> float | None:
    """Percent of the names that HAVE a 200-day average trading above it; None if none do.
    A name with no average is not 'below' it, it is not counted."""
    measured = [i for i in sets if i.ema200 is not None]
    if not measured:
        return None
    return 100.0 * sum(1 for i in measured if i.close > i.ema200) / len(measured)


def latest_indicator_set(symbol: str, df: pd.DataFrame) -> IndicatorSet:
    """Snapshot of the last CLOSED candle — never the forming one (spec DI-1)."""
    row = df.iloc[-1]
    ts = row.name if isinstance(row.name, datetime) else datetime.fromisoformat(str(row.name))
    full = len(df) >= EMA200_MIN_BARS
    return IndicatorSet(
        symbol=symbol,
        ts=ts,
        close=float(row["close"]),
        rsi14=float(row["rsi14"]),
        macd=float(row["macd"]),
        macd_signal=float(row["macd_signal"]),
        macd_hist=float(row["macd_hist"]),
        ema20=float(row["ema20"]),
        ema50=float(row["ema50"]),
        ema200=float(row["ema200"]) if full else None,
        atr14=float(row["atr14"]),
        adx14=float(row["adx14"]),
        bb_upper=float(row["bb_upper"]),
        bb_lower=float(row["bb_lower"]),
        vwap=float(row["vwap"]),
        volume_ratio_20d=float(row["volume_ratio_20d"]),
        rel_strength=float(row["rel_strength"]),
        dist_from_52w_high=float(row["dist_from_52w_high"]) if len(df) >= HIGH_52W_BARS else None,
        realised_vol=float(row["realised_vol"]),
    )

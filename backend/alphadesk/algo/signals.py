"""Signals that need no data we do not already have (ALGORITHMS.md P1/P2).

Six measures, all computable from OHLCV and the factor panel. What they share
is that each answers a question the existing indicators cannot:

- **Amihud** — how much price a trade moves. Our liquidity model is a fitted
  constant over turnover, which says nothing about *impact*.
- **Hurst** and **OU half-life** — whether this name trends or reverts, and how
  fast. The momentum signal is applied to every stock identically today, which
  is wrong for roughly half of them.
- **CUSUM** — that the regime *broke*, as distinct from what state it is in.
- **Factor momentum** — factors themselves trend, and that is not the same
  thing as price momentum.
- **Sector-relative strength** — we compare everything to the index, so an
  ordinary bank in a soaring banking sector reads as strong.

None of them is a strategy. Each is one number that changes how another number
should be read.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRADING_DAYS = 252

# Ceiling on the factor-momentum score. An information ratio computed from
# twelve observations is unstable at the extremes, and an uncapped value
# lets one quiet stretch dominate the whole comparison.
FACTOR_MOMENTUM_CAP = 5.0


# ===========================================================================
# Amihud illiquidity (P1 #16)
# ===========================================================================


def amihud_illiquidity(
    close: pd.Series, volume: pd.Series, window: int = 60
) -> float | None:
    """Mean |return| per unit of traded value — Amihud (2002).

    The standard measure, and it answers a different question from turnover:
    turnover says how much changed hands, this says how far the price moved to
    make that happen. Two stocks with identical daily value can differ by an
    order of magnitude here, and it is the second number that decides whether
    a position can be exited at anything near the quoted price.

    Scaled by 1e6 so the output reads in sensible units rather than 1e-9.
    `None` when there is not enough history — never 0.0, which would read as
    "perfectly liquid".
    """
    if len(close) < window // 2 or len(volume) < window // 2:
        return None

    returns = close.pct_change().abs().tail(window)
    traded_value = (close * volume).tail(window)

    aligned = pd.concat([returns, traded_value], axis=1).dropna()
    aligned = aligned[aligned.iloc[:, 1] > 0]
    if len(aligned) < 10:
        return None

    ratio = (aligned.iloc[:, 0] / aligned.iloc[:, 1]).mean()
    return float(ratio * 1e6)


def illiquidity_percentile(values: dict[str, float | None]) -> dict[str, float]:
    """Cross-sectional rank, because the raw number means nothing alone.

    Amihud is not comparable across markets or even across price levels; what
    is interpretable is "this is the most illiquid decile of today's universe".
    """
    usable = {s: v for s, v in values.items() if v is not None and math.isfinite(v)}
    if len(usable) < 2:
        return {s: 0.5 for s in values}

    ranked = pd.Series(usable).rank(pct=True)
    return {s: float(ranked.get(s, 0.5)) for s in values}


# ===========================================================================
# Hurst exponent (P2 #27)
# ===========================================================================


def hurst_exponent(series: pd.Series, max_lag: int = 40) -> float | None:
    """Trending (>0.5), random (~0.5) or mean-reverting (<0.5).

    Decides whether the momentum signal even applies to this name. Applying a
    trend-following rule to a mean-reverting stock is not a weak signal, it is
    an inverted one — and today every stock gets the same treatment.

    Rescaled-range is the textbook estimator; this uses the variance of lagged
    differences, which is far more stable on the few hundred observations we
    actually have.
    """
    values = pd.Series(series).dropna().astype(float)
    if len(values) < max_lag * 2:
        return None

    # Both callers pass closes, so a non-positive value is bad data rather than
    # a valid input. Without this the log returns NaN, the slope comes back NaN,
    # and `np.clip` turns it into a number — a fabricated exponent from a feed
    # error is exactly the kind of confident wrong answer to refuse.
    if float(values.min()) <= 0:
        return None

    prices = np.log(values.to_numpy())
    lags = range(2, min(max_lag, len(prices) // 2))

    variability = []
    usable_lags = []
    for lag in lags:
        differences = prices[lag:] - prices[:-lag]
        deviation = float(np.std(differences))
        if deviation > 0:
            variability.append(deviation)
            usable_lags.append(lag)

    if len(usable_lags) < 5:
        return None

    # slope of log(std) against log(lag) is the Hurst exponent
    slope = np.polyfit(np.log(usable_lags), np.log(variability), 1)[0]
    return float(np.clip(slope, 0.0, 1.0))


# The Hurst estimator's spread under the null, measured by simulating pure
# random walks: sd ~ 1.35 / sqrt(n). At n=400 that is 0.069, so the textbook
# 0.45/0.55 bands sit *inside* the noise - they label 53% of random walks as
# trending or mean-reverting. A coin flip presented as a signal is worse than
# no signal, because someone acts on it.
HURST_NULL_SPREAD = 1.35


def hurst_band(n: int, sigmas: float = 2.0) -> float:
    """Half-width of the band around 0.5 within which nothing is claimed."""
    if n < 2:
        return 0.5
    return min(0.5, sigmas * HURST_NULL_SPREAD / math.sqrt(n))


def trend_character(hurst: float | None, n: int | None = None) -> str:
    """Trending, mean-reverting, or not distinguishable from a random walk.

    `n` is the number of observations the estimate came from. Without it the
    band cannot be set, and a fixed band is wrong at every length: too tight on
    short series (false signals) and needlessly loose on long ones.
    """
    if hurst is None:
        return "unknown"
    if n is None:
        # No length given: use the widest defensible band rather than the
        # tightest. Claiming less is the safe direction to be wrong in.
        band = hurst_band(200)
    else:
        band = hurst_band(n)

    if hurst > 0.5 + band:
        return "trending"
    # Not `0.5 - band`: the estimator is biased low on random walks, so that line called 8.5% of
    # 400-bar walks (29% at 100) mean-reverting. The same null-calibrated test the contrarian tilt
    # uses (defined below; resolved at call time). Without a length, the shortest calibrated
    # length's threshold, the strictest; below it nothing is claimed.
    if mean_reversion_established(hurst, min(HURST_NULL_LOWER_2_5) if n is None else n):
        return "mean_reverting"
    return "random_walk"


# The band above is centred on 0.5, but this estimator is biased LOW on random walks: its mean is
# 0.33 at n=100, 0.43 at 200, 0.47 at 400, 0.48 at 800 (10,000 simulated Gaussian random walks per
# length, seed 2026, H17). A band centred on 0.5 therefore called 8.5% of 400-bar random walks
# "mean_reverting" (14% at 200 bars, 29% at 100) while its "trending" side fired ~0.3%; a reader
# that trusts that label buys noise. The test below uses the estimator's own null instead: the
# 2.5% lower quantile of `hurst_exponent` on random walks of that length, rounded DOWN
# (stricter). `trend_character` (evidence packs, position health) and the contrarian tilt both use
# it since 2026-10-05. Re-measure if `hurst_exponent` or its `max_lag` changes.
HURST_NULL_LOWER_2_5: dict[int, float] = {
    100: 0.060, 120: 0.098, 150: 0.150, 200: 0.216, 250: 0.250,
    300: 0.278, 400: 0.316, 500: 0.344, 600: 0.361, 800: 0.382,
}


def mean_reversion_established(hurst: float | None, n: int) -> bool | None:
    """Is the exponent low enough that a random walk of this length would produce it < 2.5% of
    the time? None when it cannot be said: no estimate, or fewer bars than the shortest length
    calibrated (below 100 the estimator's null spans almost the whole range).

    Between calibrated lengths the threshold of the next SHORTER length is used; the quantile
    rises with n, so that is the stricter side, and claiming less is the safe way to be wrong.
    """
    if hurst is None or n < min(HURST_NULL_LOWER_2_5):
        return None
    length = max(k for k in HURST_NULL_LOWER_2_5 if k <= n)
    threshold = min(HURST_NULL_LOWER_2_5[length], 0.5 - hurst_band(n))
    return hurst < threshold


# ===========================================================================
# Ornstein-Uhlenbeck half-life (P1 #20)
# ===========================================================================


def mean_reversion_half_life(series: pd.Series) -> float | None:
    """Days for a deviation from the mean to decay by half.

    Where Hurst says *whether* a name reverts, this says *how fast*, which is
    what decides the holding period. A half-life of three days and one of ninety
    are opposite trades on the same signal.

    `None` when the fitted process is not mean-reverting, which is the honest
    answer rather than an enormous number.
    """
    values = pd.Series(series).dropna().astype(float)
    if len(values) < 30:
        return None

    lagged = values.shift(1).dropna()
    delta = (values - values.shift(1)).dropna()
    aligned = pd.concat([lagged, delta], axis=1).dropna()
    if len(aligned) < 20:
        return None

    x = aligned.iloc[:, 0].to_numpy()
    y = aligned.iloc[:, 1].to_numpy()
    if float(np.std(x)) < 1e-12:
        return None

    # delta_t = lambda * (x_{t-1}) + c; mean reversion needs lambda < 0
    lam = float(np.polyfit(x, y, 1)[0])
    if lam >= -1e-9:
        return None

    return float(-math.log(2.0) / lam)


# ===========================================================================
# CUSUM change-point detection (P1 #19)
# ===========================================================================


def cusum_threshold(n: int) -> float:
    """Detection threshold that keeps the false-alarm rate low over `n` bars.

    The textbook h=5, k=0.5 pair is tuned for *continuous* monitoring, where an
    in-control run length near 500 is fine because you accept a periodic false
    alarm. Asking "did this 400-bar series break" is a different question, and
    at h=5 the answer is yes 59% of the time on pure noise.

    Calibrated by simulation: h=8 gives roughly 1.5% at n=400.
    """
    return 4.5 + 0.6 * math.log(max(n, 2))


def cusum_break(
    series: pd.Series, threshold_sigmas: float | None = None,
    drift_sigmas: float = 0.5,
) -> dict:
    """Has the process broken, and when.

    Complements a regime classifier rather than duplicating it: a classifier
    assigns a *state* and will happily report "risk-off" for six months. This
    detects the *break* — the day the behaviour changed — which is the thing
    that should invalidate a thesis.

    Two-sided, with a drift allowance so ordinary noise does not accumulate into
    a false alarm.
    """
    values = pd.Series(series).dropna().astype(float)
    if len(values) < 30:
        return {"detected": False, "reason": "not enough history"}

    changes = values.pct_change().dropna()
    sigma = float(changes.std())
    if sigma < 1e-12:
        return {"detected": False, "reason": "no variation"}

    if threshold_sigmas is None:
        threshold_sigmas = cusum_threshold(len(changes))

    mean = float(changes.mean())
    standardised = (changes - mean) / sigma
    drift = drift_sigmas

    positive = negative = 0.0
    detected_at = None
    peak = 0.0

    for timestamp, value in standardised.items():
        positive = max(0.0, positive + value - drift)
        negative = max(0.0, negative - value - drift)
        peak = max(peak, positive, negative)
        if max(positive, negative) > threshold_sigmas and detected_at is None:
            detected_at = timestamp
            direction = "upward" if positive > negative else "downward"
            return {
                "detected": True,
                "at": str(timestamp),
                "direction": direction,
                "statistic": round(max(positive, negative), 3),
                "threshold": threshold_sigmas,
                "bars_since": int(len(standardised) - standardised.index.get_loc(timestamp)),
            }

    return {
        "detected": False,
        "peak_statistic": round(peak, 3),
        "threshold": threshold_sigmas,
    }


def downside_break(
    series: pd.Series,
    baseline_frac: float = 0.5,
    drift_sigmas: float = 0.5,
    threshold_sigmas: float | None = None,
) -> dict:
    """Has the level shifted *down* against an earlier baseline?

    Page's CUSUM in its original form, where the target mean comes from an
    in-control baseline period rather than from the whole sample.

    `cusum_break` above standardises against the pooled mean, which answers a
    different question: "did anything change anywhere". On a flat-then-falling
    series that fires *upward*, at the start — the flat half genuinely does sit
    above the pooled mean. Correct, and useless for deciding whether to sell,
    because the direction is backwards and the date is months early.

    One-sided on purpose. A rally is not a reason to exit, so accumulating the
    upside here would only add false alarms to a decision that is already
    biased toward action.

    Measured against the null at `cusum_threshold`: 3.8% / 2.8% / 2.8% false
    alarms on pure noise at n = 130 / 260 / 400, and it finds a -1%/day regime
    shift 100% of the time. Re-measure if the threshold moves.
    """
    values = pd.Series(series).dropna().astype(float)
    if len(values) < 60:
        return {"detected": False, "reason": "not enough history"}

    changes = values.pct_change().dropna()
    split = int(len(changes) * baseline_frac)
    baseline, monitored = changes.iloc[:split], changes.iloc[split:]
    if len(baseline) < 20 or len(monitored) < 10:
        return {"detected": False, "reason": "not enough history"}

    sigma = float(baseline.std())
    if sigma < 1e-12:
        return {"detected": False, "reason": "no variation"}

    if threshold_sigmas is None:
        threshold_sigmas = cusum_threshold(len(monitored))

    # Has it come back? The detector fires on the day the level shifted, and
    # says nothing about the days after. A name that broke down in March and
    # recovered by June has a real break in its history and no live problem,
    # so the price is checked against the baseline level as well as the date.
    baseline_level = float(values.iloc[: split + 1].mean())
    last = float(values.iloc[-1])
    recovered = last >= baseline_level

    target = float(baseline.mean())
    standardised = (monitored - target) / sigma

    negative = 0.0
    peak = 0.0
    for offset, value in enumerate(standardised.to_numpy()):
        negative = max(0.0, negative - value - drift_sigmas)
        peak = max(peak, negative)
        if negative > threshold_sigmas:
            return {
                "detected": True,
                "direction": "downward",
                "statistic": round(negative, 3),
                "threshold": round(threshold_sigmas, 3),
                "bars_since": int(len(standardised) - offset),
                "recovered": recovered,
                "drawdown_from_baseline": round((last / baseline_level - 1) * 100, 2),
            }

    return {
        "detected": False,
        "peak_statistic": round(peak, 3),
        "threshold": round(threshold_sigmas, 3),
        "recovered": recovered,
    }


def upside_break(
    series: pd.Series,
    baseline_frac: float = 0.5,
    drift_sigmas: float = 0.5,
    threshold_sigmas: float | None = None,
) -> dict:
    """Has the level shifted *up* against an earlier baseline? (H17, turnaround.)

    Computed BY `downside_break` on the mirrored path, whose daily change is exactly minus this
    one's, so the detector, its constants and its null calibration are the same code. Not
    `cusum_break`: its pooled-mean standardisation reads a fall-then-recovery as a break in
    either direction (on 200 simulated V-shaped recoveries it said "upward" 30 times,
    "downward" 27 and nothing 143), which is no use for "has this turned".
    """
    values = pd.Series(series).dropna().astype(float)
    changes = values.pct_change().dropna()
    if len(values) < 2 or float(values.min()) <= 0:
        return {"detected": False, "reason": "not enough history"}
    if bool((changes >= 1.0).any()):
        return {"detected": False, "reason": "a one-day gain of 100% or more cannot be mirrored"}
    mirrored = pd.concat([pd.Series([1.0], index=values.index[:1]), (1.0 - changes).cumprod()])
    out = downside_break(mirrored, baseline_frac, drift_sigmas, threshold_sigmas)
    if not out["detected"]:
        return {k: v for k, v in out.items() if k in ("detected", "reason", "peak_statistic",
                                                      "threshold")}
    return {"detected": True, "direction": "upward", "statistic": out["statistic"],
            "threshold": out["threshold"], "bars_since": out["bars_since"]}


# ===========================================================================
# Factor momentum (P1 #18)
# ===========================================================================


def factor_momentum(
    panel: pd.DataFrame, lookback: int = 12, skip: int = 1
) -> dict[str, float]:
    """Are the factors themselves trending?

    Distinct from price momentum and not subsumed by it: the *value* factor can
    be in a drawdown while individual cheap stocks rally. Skipping the most
    recent period is the standard construction — the last month is dominated by
    short-term reversal, which is a different effect pointing the other way.
    """
    if panel.empty or len(panel) < lookback + skip:
        return {}

    window = panel.iloc[-(lookback + skip):-skip] if skip else panel.iloc[-lookback:]
    if window.empty:
        return {}

    out: dict[str, float] = {}
    for column in panel.columns:
        series = window[column].dropna()
        if len(series) < 3:
            continue
        mean = float(series.mean())
        deviation = float(series.std(ddof=1)) if len(series) > 1 else 0.0

        # An information-ratio style score: a factor drifting up steadily is a
        # stronger statement than one that spiked once.
        if deviation > 1e-12:
            out[column] = round(float(np.clip(mean / deviation, -FACTOR_MOMENTUM_CAP,
                                              FACTOR_MOMENTUM_CAP)), 4)
        elif abs(mean) > 1e-12:
            # Zero variance with a non-zero mean is the *strongest* possible
            # drift, not the absence of one. Returning 0.0 here would report a
            # perfectly steady factor as having no momentum at all.
            out[column] = float(math.copysign(FACTOR_MOMENTUM_CAP, mean))
        else:
            out[column] = 0.0
    return out


# ===========================================================================
# Sector-relative strength (P2 #28)
# ===========================================================================


def sector_relative_strength(
    returns: dict[str, float], sectors: dict[str, str], min_members: int = 3
) -> dict[str, float]:
    """Performance against the stock's own sector, not against the index.

    Comparing everything to the index means an ordinary bank in a soaring
    banking sector reads as strong, and a genuinely exceptional pharma name in
    a falling sector reads as weak. Both are the sector talking, not the stock.

    Sectors with too few members are left at 0.0: two names do not make a peer
    group, and pretending otherwise manufactures a signal out of one comparison.
    """
    by_sector: dict[str, list[str]] = {}
    for symbol in returns:
        by_sector.setdefault(sectors.get(symbol, "UNKNOWN"), []).append(symbol)

    out: dict[str, float] = {}
    for members in by_sector.values():
        if len(members) < min_members:
            out.update({s: 0.0 for s in members})
            continue
        # Median, not mean: one stock that doubled should not redefine the peer
        # group everyone else is measured against.
        peer = float(np.median([returns[s] for s in members]))
        for symbol in members:
            out[symbol] = round(returns[symbol] - peer, 4)

    return out


# ===========================================================================
# One call
# ===========================================================================


def describe(
    close: pd.Series, volume: pd.Series | None = None
) -> dict:
    """Every single-series measure at once, for the evidence pack."""
    hurst = hurst_exponent(close)
    half_life = mean_reversion_half_life(close)
    observations = int(pd.Series(close).dropna().shape[0])

    return {
        "hurst": round(hurst, 4) if hurst is not None else None,
        "character": trend_character(hurst, observations),
        "hurst_band": round(hurst_band(observations), 4),
        "half_life_days": round(half_life, 1) if half_life is not None else None,
        "amihud": (
            round(amihud_illiquidity(close, volume), 6)
            if volume is not None and amihud_illiquidity(close, volume) is not None
            else None
        ),
        "break": cusum_break(close),
        "note": (
            "character decides whether the momentum signal applies at all; "
            "half-life decides the holding period"
        ),
    }

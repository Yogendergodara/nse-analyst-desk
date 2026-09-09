"""Upgrades to the deterministic core (spec ALG-7, ALG-10, ALG-11, ALG-14).

Replaces the placeholders the first pass shipped:

  GARCH(1,1)              was: EWMA only
  isotonic calibration    was: a hard-coded logistic squash
  hierarchical clustering was: greedy pairwise de-correlation
  anomaly detection       was: absent
  multi-timeframe trend   was: a declared tool with no implementation

All fitted by numerical optimisation on numpy alone — no scipy/sklearn — so the
training path runs anywhere the platform runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ===========================================================================
# GARCH(1,1) - ALG-7
# ===========================================================================


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    sigma2: float            # latest conditional variance (daily)
    converged: bool
    log_likelihood: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def annualised_vol(self) -> float:
        return float(np.sqrt(self.sigma2 * TRADING_DAYS) * 100)

    @property
    def long_run_vol(self) -> float:
        """Unconditional volatility the process reverts to."""
        if self.persistence >= 1.0:
            return self.annualised_vol
        return float(np.sqrt(self.omega / (1 - self.persistence) * TRADING_DAYS) * 100)

    def forecast(self, horizon: int = 10) -> float:
        """Annualised vol over the next `horizon` sessions.

        This is the number that matters for a swing stop: not today's
        volatility, but the average expected across the holding period. A
        mean-reverting process makes those materially different after a shock.
        """
        if self.persistence >= 1.0:
            return self.annualised_vol

        long_run = self.omega / (1 - self.persistence)
        total = 0.0
        sigma2 = self.sigma2
        for _ in range(max(horizon, 1)):
            total += sigma2
            sigma2 = long_run + self.persistence * (sigma2 - long_run)
        return float(np.sqrt(total / max(horizon, 1) * TRADING_DAYS) * 100)


def _garch_nll(params: np.ndarray, returns: np.ndarray) -> float:
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e10

    var = np.var(returns)
    sigma2 = var
    nll = 0.0
    for r in returns:
        if sigma2 <= 1e-12:
            return 1e10
        nll += math.log(sigma2) + (r * r) / sigma2
        sigma2 = omega + alpha * r * r + beta * sigma2
    return 0.5 * nll


def fit_garch(close: pd.Series, max_iter: int = 60) -> GarchFit:
    """Fit GARCH(1,1) by Nelder-Mead style coordinate search.

    Falls back to an EWMA-equivalent parameterisation when the series is too
    short to identify three parameters — reporting `converged=False` rather
    than pretending to a fit it does not have.
    """
    returns = np.log(close / close.shift(1)).dropna().to_numpy()
    returns = returns[np.isfinite(returns)]

    if len(returns) < 60:
        var = float(np.var(returns)) if len(returns) > 2 else 1e-6
        return GarchFit(
            omega=var * 0.06, alpha=0.06, beta=0.94, sigma2=var,
            converged=False, log_likelihood=0.0,
        )

    var = float(np.var(returns))
    best = np.array([var * 0.05, 0.08, 0.88])
    best_nll = _garch_nll(best, returns)

    # coordinate descent with shrinking steps - robust and dependency-free
    steps = np.array([var * 0.05, 0.05, 0.05])
    for _ in range(max_iter):
        improved = False
        for i in range(3):
            for direction in (1, -1):
                candidate = best.copy()
                candidate[i] += direction * steps[i]
                nll = _garch_nll(candidate, returns)
                if nll < best_nll:
                    best, best_nll, improved = candidate, nll, True
        if not improved:
            steps *= 0.5
            if np.all(steps < 1e-8):
                break

    omega, alpha, beta = best
    sigma2 = var
    for r in returns:
        sigma2 = omega + alpha * r * r + beta * sigma2

    return GarchFit(
        omega=float(omega), alpha=float(alpha), beta=float(beta), sigma2=float(sigma2),
        converged=True, log_likelihood=float(-best_nll),
    )


# ===========================================================================
# Isotonic calibration - ALG-11
# ===========================================================================


class IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression.

    Maps a raw score to a probability using only the *order* of the scores, so
    it can correct a systematically overconfident model without assuming any
    functional form. This is what makes "72% confidence" mean 72%.
    """

    def __init__(self) -> None:
        self.x: np.ndarray = np.array([])
        self.y: np.ndarray = np.array([])
        self.fitted = False

    def fit(self, scores: np.ndarray, outcomes: np.ndarray) -> "IsotonicCalibrator":
        if len(scores) < 20:
            self.fitted = False
            return self

        order = np.argsort(scores)
        x = np.asarray(scores, dtype=float)[order]
        y = np.asarray(outcomes, dtype=float)[order]

        # pool adjacent violators
        values = list(y)
        weights = [1.0] * len(y)
        i = 0
        while i < len(values) - 1:
            if values[i] > values[i + 1]:
                total_w = weights[i] + weights[i + 1]
                pooled = (values[i] * weights[i] + values[i + 1] * weights[i + 1]) / total_w
                values[i:i + 2] = [pooled]
                weights[i:i + 2] = [total_w]
                x = np.delete(x, i + 1)
                i = max(i - 1, 0)
            else:
                i += 1

        self.x = x
        self.y = np.clip(np.array(values), 0.01, 0.99)
        self.fitted = True
        return self

    def predict(self, scores: np.ndarray | float) -> np.ndarray | float:
        scalar = np.isscalar(scores)
        s = np.atleast_1d(np.asarray(scores, dtype=float))
        if not self.fitted or len(self.x) == 0:
            out = 1 / (1 + np.exp(-(0.55 * s - 0.75)))     # documented cold-start prior
        else:
            out = np.interp(s, self.x, self.y)
        return float(out[0]) if scalar else out

    def reliability(self, scores: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> list[dict]:
        """Calibration curve: predicted vs realised, per bucket."""
        p = np.atleast_1d(self.predict(scores))
        edges = np.linspace(0, 1, bins + 1)
        curve = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (p >= lo) & (p < hi)
            if mask.sum() >= 3:
                curve.append({
                    "bucket": f"{lo:.1f}-{hi:.1f}",
                    "predicted": round(float(p[mask].mean()), 3),
                    "actual": round(float(np.asarray(outcomes)[mask].mean()), 3),
                    "n": int(mask.sum()),
                })
        return curve


def expected_calibration_error(predicted: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> float:
    """Mean gap between claimed and realised probability. 0 is perfect."""
    predicted = np.asarray(predicted, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    if len(predicted) == 0:
        return 0.0

    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (predicted >= lo) & (predicted < hi)
        if mask.sum():
            error += (mask.sum() / len(predicted)) * abs(
                predicted[mask].mean() - outcomes[mask].mean()
            )
    return float(error)


# ===========================================================================
# Hierarchical correlation clustering - ALG-10
# ===========================================================================


@dataclass
class ClusterResult:
    labels: dict[str, int]
    representatives: list[str]
    clusters: dict[int, list[str]] = field(default_factory=dict)


def hierarchical_cluster(
    corr: pd.DataFrame, threshold: float = 0.7, ranking: list[str] | None = None
) -> ClusterResult:
    """Average-linkage agglomerative clustering on correlation distance.

    Greedy pairwise de-correlation misses transitive clusters: A~B and B~C but
    A vs C below the bar still means three positions on one bet. Linkage over
    the full distance matrix catches that.
    """
    if corr.empty or len(corr.columns) < 2:
        symbols = list(corr.columns)
        return ClusterResult(
            labels={s: i for i, s in enumerate(symbols)},
            representatives=symbols,
            clusters={i: [s] for i, s in enumerate(symbols)},
        )

    symbols = list(corr.columns)
    distance = 1.0 - corr.abs().to_numpy()
    np.fill_diagonal(distance, 0.0)
    cut = 1.0 - threshold

    clusters: dict[int, list[int]] = {i: [i] for i in range(len(symbols))}

    while len(clusters) > 1:
        best_pair, best_dist = None, np.inf
        keys = list(clusters)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = clusters[keys[i]], clusters[keys[j]]
                d = float(np.mean([distance[x][y] for x in a for y in b]))   # average linkage
                if d < best_dist:
                    best_pair, best_dist = (keys[i], keys[j]), d

        if best_pair is None or best_dist > cut:
            break
        a, b = best_pair
        clusters[a].extend(clusters.pop(b))

    labels: dict[str, int] = {}
    grouped: dict[int, list[str]] = {}
    for new_id, members in enumerate(clusters.values()):
        names = [symbols[m] for m in members]
        grouped[new_id] = names
        for name in names:
            labels[name] = new_id

    order = ranking or symbols
    representatives = []
    for cluster_id, names in grouped.items():
        best = min(names, key=lambda n: order.index(n) if n in order else 10**6)
        representatives.append(best)

    representatives.sort(key=lambda n: order.index(n) if n in order else 10**6)
    return ClusterResult(labels=labels, representatives=representatives, clusters=grouped)


# ===========================================================================
# Anomaly detection - ALG-14
# ===========================================================================


@dataclass
class Anomaly:
    kind: str
    zscore: float
    detail: str

    @property
    def severity(self) -> str:
        z = abs(self.zscore)
        return "high" if z >= 4 else "medium" if z >= 3 else "low"


def detect_anomalies(df: pd.DataFrame, lookback: int = 60) -> list[Anomaly]:
    """Robust z-scores on volume, range and gaps.

    Uses median/MAD rather than mean/std: a single 10x volume spike inflates the
    standard deviation enough to hide itself.
    """
    if len(df) < 30:
        return []

    out: list[Anomaly] = []
    window = df.tail(lookback)

    def robust_z(series: pd.Series) -> float:
        values = series.to_numpy(dtype=float)
        median = float(np.median(values[:-1]))
        mad = float(np.median(np.abs(values[:-1] - median)))
        scale = mad * 1.4826 if mad > 1e-9 else float(np.std(values[:-1]))
        if scale < 1e-9:
            return 0.0
        return float((values[-1] - median) / scale)

    z_vol = robust_z(window["volume"])
    if z_vol >= 3:
        out.append(Anomaly("volume_spike", z_vol,
                           f"volume {z_vol:.1f} robust sd above its median"))

    daily_range = (window["high"] - window["low"]) / window["close"]
    z_range = robust_z(daily_range)
    if z_range >= 3:
        out.append(Anomaly("range_expansion", z_range,
                           f"daily range {z_range:.1f} sd above normal"))

    if len(window) >= 2:
        gap = (float(window["open"].iloc[-1]) / float(window["close"].iloc[-2]) - 1) * 100
        gaps = (window["open"] / window["close"].shift(1) - 1).dropna() * 100
        scale = float(np.median(np.abs(gaps - np.median(gaps)))) * 1.4826
        if scale > 1e-9 and abs(gap) / scale >= 3:
            out.append(Anomaly("price_gap", gap / scale,
                               f"{gap:+.1f}% gap, {abs(gap) / scale:.1f} sd"))

    returns = window["close"].pct_change().dropna()
    if len(returns) > 5:
        z_ret = robust_z(returns)
        if abs(z_ret) >= 3.5:
            out.append(Anomaly("price_shock", z_ret,
                               f"move {abs(z_ret):.1f} sd from typical"))

    return out


# ===========================================================================
# Multi-timeframe trend - MCP tool `technical.multi_tf_trend`
# ===========================================================================


def multi_timeframe_trend(daily: pd.DataFrame) -> dict:
    """Trend agreement across daily, weekly and monthly, rolled up from daily.

    Resampling from one series keeps the timeframes consistent; fetching them
    separately from a vendor is a common source of silent disagreement.
    """
    if len(daily) < 60:
        return {"error": "insufficient history"}

    frames = {
        "daily": daily,
        "weekly": daily.resample("W").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(),
        "monthly": daily.resample("ME").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(),
    }

    result: dict[str, dict] = {}
    votes = 0
    counted = 0

    for name, frame in frames.items():
        if len(frame) < 12:
            result[name] = {"trend": "insufficient", "score": 0}
            continue

        close = frame["close"]
        fast = close.ewm(span=10, adjust=False).mean().iloc[-1]
        slow = close.ewm(span=30, adjust=False).mean().iloc[-1]
        last = float(close.iloc[-1])
        slope = float(close.iloc[-1] / close.iloc[-min(len(close) - 1, 10)] - 1) * 100

        score = 0
        score += 1 if last > fast else -1
        score += 1 if fast > slow else -1
        score += 1 if slope > 0 else -1

        result[name] = {
            "trend": "up" if score >= 2 else "down" if score <= -2 else "sideways",
            "score": score,
            "slope_pct": round(slope, 2),
            "above_fast_ema": bool(last > fast),
        }
        votes += score
        counted += 1

    aligned = counted > 0 and len({result[k]["trend"] for k in result
                                   if result[k]["trend"] != "insufficient"}) == 1

    return {
        **result,
        "aligned": aligned,
        "net_score": votes,
        "verdict": (
            "all timeframes agree" if aligned
            else "mixed - lower timeframe may be noise" if abs(votes) < 3
            else "majority trend with one dissenting timeframe"
        ),
    }

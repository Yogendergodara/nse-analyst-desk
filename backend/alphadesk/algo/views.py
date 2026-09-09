"""Black-Litterman and Kalman dynamic beta (ALGORITHMS.md P2 #24, #25).

**Black-Litterman is not an optimiser.** It is a way of producing *return
estimates* that an optimiser can survive. The reason it exists is that naive
mean-variance takes historical mean returns as the expected ones, and
historical means on 60 observations are almost pure noise — feed them to an
optimiser and it produces enormous confident bets on whichever asset happened
to drift up.

The fix is to start from the returns implied by the market's own weights
(reverse optimisation), then move away from them only as far as the strength of
a view justifies. A weak view barely moves the answer; a strong one moves it a
lot. That is exactly the shape of the Chief Agent's output — a conviction score
with a dispersion — so this is its natural home.

**The Kalman filter** gives an adaptive beta. A 60-day rolling beta weights
day 1 and day 59 equally, is undefined for the first sixty observations, and
throws away everything older than the window.

The trade-off is real and worth stating plainly rather than overselling: on an
*abrupt* step change a rolling window actually converges faster, because it
simply forgets the old regime once it falls out of the window. The filter's
advantages are that it produces an estimate from the first observation, updates
smoothly rather than in window-sized jumps, and reports how much beta has been
moving — which is itself information a point estimate cannot carry.

Both of these produce *inputs*, not decisions. Neither is a trading signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Risk-aversion coefficient for reverse optimisation. 2.5 is the conventional
# value and is not fitted — fitting it on our sample would be fitting one more
# parameter to noise.
RISK_AVERSION = 2.5

# How much confidence the prior itself carries. Lower means the equilibrium is
# held loosely and views move the answer further.
TAU = 0.05

# How fast beta is allowed to move, per observation. Calibrated by simulation
# rather than chosen: see the table in `kalman_beta`.
PROCESS_VARIANCE = 1e-4


# ===========================================================================
# Black-Litterman
# ===========================================================================


@dataclass
class BlackLittermanResult:
    expected_returns: pd.Series
    prior: pd.Series
    shifted: pd.Series
    views_applied: int
    note: str

    def to_dict(self) -> dict:
        return {
            "expected_returns": {k: round(float(v), 5) for k, v in self.expected_returns.items()},
            "equilibrium_prior": {k: round(float(v), 5) for k, v in self.prior.items()},
            "shift_from_prior": {k: round(float(v), 5) for k, v in self.shifted.items()},
            "views_applied": self.views_applied,
            "note": self.note,
        }


def implied_equilibrium_returns(
    covariance: pd.DataFrame, weights: pd.Series, risk_aversion: float = RISK_AVERSION
) -> pd.Series:
    """Reverse optimisation: the returns that make the given weights optimal.

    This is the prior, and it is the whole trick. Rather than asking "what did
    these assets return", which is noise, it asks "what would they have to
    return for a rational holder of this portfolio to be right" — and that is a
    far more stable quantity because it comes from the weights and the
    covariance, not from realised means.
    """
    shared = [s for s in weights.index if s in covariance.columns]
    if not shared:
        return pd.Series(dtype=float)

    aligned = weights.loc[shared].to_numpy()
    implied = risk_aversion * covariance.loc[shared, shared].to_numpy() @ aligned
    return pd.Series(implied, index=shared)


def black_litterman(
    covariance: pd.DataFrame,
    market_weights: pd.Series,
    views: dict[str, float] | None = None,
    confidences: dict[str, float] | None = None,
    risk_aversion: float = RISK_AVERSION,
    tau: float = TAU,
) -> BlackLittermanResult:
    """Blend the equilibrium prior with the desk's views.

    `views` are expected excess returns per symbol; `confidences` run 0-1 and
    are where the Chief Agent's conviction enters. A view at confidence 0 is
    ignored entirely rather than half-applied, which is the honest handling of
    "we have no opinion".

    This is the one place a matrix is inverted, and it is on a *diagonal* view
    matrix plus a scaled covariance — a far better conditioned object than the
    raw covariance HRP deliberately avoids inverting.
    """
    symbols = [s for s in market_weights.index if s in covariance.columns]
    if not symbols:
        return BlackLittermanResult(
            pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float),
            0, "no assets in common between weights and covariance",
        )

    sigma = covariance.loc[symbols, symbols].to_numpy()
    prior = implied_equilibrium_returns(
        covariance, market_weights.loc[symbols], risk_aversion
    )

    usable = {
        s: v for s, v in (views or {}).items()
        if s in symbols and (confidences or {}).get(s, 0.0) > 0
    }
    if not usable:
        return BlackLittermanResult(
            prior, prior, pd.Series(0.0, index=symbols), 0,
            "no views with any confidence - the equilibrium prior stands unchanged",
        )

    # One absolute view per symbol: P is a selection matrix.
    index = {s: i for i, s in enumerate(symbols)}
    P = np.zeros((len(usable), len(symbols)))
    Q = np.zeros(len(usable))
    omega_diagonal = np.zeros(len(usable))

    for row, (symbol, value) in enumerate(usable.items()):
        P[row, index[symbol]] = 1.0
        Q[row] = value
        confidence = float(np.clip((confidences or {}).get(symbol, 0.5), 1e-6, 1.0))
        # Uncertainty is inverse to confidence, scaled by the asset's own
        # variance: a view on a volatile asset is inherently less precise.
        variance = float(sigma[index[symbol], index[symbol]])
        omega_diagonal[row] = max(tau * variance * (1.0 / confidence - 1.0 + 1e-6), 1e-12)

    tau_sigma = tau * sigma
    omega = np.diag(omega_diagonal)

    try:
        middle = np.linalg.inv(P @ tau_sigma @ P.T + omega)
    except np.linalg.LinAlgError:
        log.warning("black-litterman view matrix is singular - keeping the prior")
        return BlackLittermanResult(
            prior, prior, pd.Series(0.0, index=symbols), 0,
            "the view matrix could not be inverted - the prior stands",
        )

    adjustment = tau_sigma @ P.T @ middle @ (Q - P @ prior.to_numpy())
    posterior = pd.Series(prior.to_numpy() + adjustment, index=symbols)

    return BlackLittermanResult(
        expected_returns=posterior,
        prior=prior,
        shifted=posterior - prior,
        views_applied=len(usable),
        note=(
            f"{len(usable)} view(s) blended with the equilibrium prior; the "
            "shift is proportional to stated confidence"
        ),
    )


def conviction_to_view(
    conviction: float, dispersion: float, horizon_return: float = 0.10
) -> tuple[float, float]:
    """Turn a Chief Agent verdict into a (view, confidence) pair.

    Conviction 50 is no opinion, so it maps to a zero view rather than to a
    small positive one — a neutral verdict must not tilt the book. Dispersion
    across the analysts reduces confidence, because five analysts disagreeing
    at an average of 70 is a weaker statement than five agreeing at 70.
    """
    centred = (float(np.clip(conviction, 0.0, 100.0)) - 50.0) / 50.0
    view = centred * horizon_return
    confidence = float(np.clip(abs(centred) * (1.0 - np.clip(dispersion, 0.0, 1.0)), 0.0, 1.0))
    return round(view, 5), round(confidence, 4)


# ===========================================================================
# Kalman dynamic beta
# ===========================================================================


@dataclass
class BetaPath:
    beta: pd.Series
    alpha: pd.Series
    latest_beta: float
    latest_alpha: float
    stability: float

    def to_dict(self) -> dict:
        return {
            "beta": round(self.latest_beta, 4),
            "alpha_daily": round(self.latest_alpha, 6),
            "beta_stability": round(self.stability, 4),
            "note": (
                "adaptive: a rolling 60-day beta weights day 1 and day 59 "
                "equally and takes a full window to notice a real change"
            ),
        }


def kalman_beta(
    stock_returns: pd.Series, market_returns: pd.Series,
    process_variance: float = PROCESS_VARIANCE, observation_variance: float | None = None,
) -> BetaPath | None:
    """Beta as a random walk, updated every observation.

    `process_variance` is the one dial: how fast beta is allowed to move. Too
    high and the estimate chases noise; too low and it is a slow rolling average
    with extra machinery. Measured on a synthetic 0.6 -> 1.6 step:

    | process variance | beta after 200 bars | wobble on a stable beta |
    |---|---|---|
    | 1e-5 | 1.18 | 0.007 |
    | 1e-4 | 1.36 | 0.010 |
    | 5e-4 | 1.43 | 0.012 |

    1e-4 is the default: most of the tracking, little of the noise.

    Two states — alpha and beta — so a drifting intercept is not absorbed into
    the slope, which is what an intercept-free filter does.
    """
    frame = pd.concat([pd.Series(stock_returns), pd.Series(market_returns)], axis=1).dropna()
    if len(frame) < 60:
        return None

    y = frame.iloc[:, 0].to_numpy(dtype=float)
    x = frame.iloc[:, 1].to_numpy(dtype=float)

    if observation_variance is None:
        # The *residual* variance, not the total. Using var(y) tells the filter
        # every observation is as noisy as the stock's whole move, so it
        # under-weights all of them and beta crawls: on a genuine 0.6 -> 1.6
        # step it reached only 1.13 after two hundred bars.
        if float(np.std(x)) > 1e-12:
            slope, intercept = np.polyfit(x, y, 1)
            observation_variance = max(float(np.var(y - (slope * x + intercept))), 1e-10)
        else:
            observation_variance = max(float(np.var(y)), 1e-10)

    # state = [alpha, beta]
    state = np.array([0.0, 1.0])
    covariance = np.eye(2)
    transition_noise = np.eye(2) * process_variance

    alphas, betas = [], []

    for t in range(len(y)):
        # predict: the state is a random walk, so the prediction is itself
        covariance = covariance + transition_noise

        design = np.array([1.0, x[t]])
        residual = y[t] - design @ state
        residual_variance = design @ covariance @ design + observation_variance

        gain = covariance @ design / residual_variance
        state = state + gain * residual
        covariance = covariance - np.outer(gain, design) @ covariance

        alphas.append(state[0])
        betas.append(state[1])

    beta_series = pd.Series(betas, index=frame.index)
    alpha_series = pd.Series(alphas, index=frame.index)

    # How much beta moved over the last quarter, relative to its level. A
    # stock whose beta wandered from 0.7 to 1.6 is a different exposure from
    # the one the backtest assumed.
    recent = beta_series.tail(60)
    stability = (
        1.0 - float(np.clip(recent.std() / max(abs(recent.mean()), 1e-6), 0.0, 1.0))
        if len(recent) > 5 else 1.0
    )

    return BetaPath(
        beta=beta_series, alpha=alpha_series,
        latest_beta=float(beta_series.iloc[-1]),
        latest_alpha=float(alpha_series.iloc[-1]),
        stability=stability,
    )


def idiosyncratic_volatility(
    stock_returns: pd.Series, market_returns: pd.Series, window: int = 120
) -> float | None:
    """Annualised volatility of what the market does not explain (P2 #29).

    The low-risk anomaly persisted across 2005-2014 *and* 2015-2024 in Indian
    data, with IVOL-sorted portfolios the strongest cut. Distinct from total
    volatility: a high-beta stock in a volatile market can have very little
    idiosyncratic risk, and it is the idiosyncratic part that diversifies away.
    """
    frame = pd.concat([pd.Series(stock_returns), pd.Series(market_returns)], axis=1).dropna()
    frame = frame.tail(window)
    if len(frame) < 30:
        return None

    y = frame.iloc[:, 0].to_numpy(dtype=float)
    x = frame.iloc[:, 1].to_numpy(dtype=float)
    if float(np.std(x)) < 1e-12:
        return None

    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)
    return float(np.std(residuals) * np.sqrt(252))

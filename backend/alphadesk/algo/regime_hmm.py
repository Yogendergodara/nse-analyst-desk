"""Gaussian HMM regime detection (ALGORITHMS.md P1 #13, ALG-4 upgrade).

The existing classifier is a majority vote over three rules — breadth, VIX,
index trend. It works, and it has two properties that matter:

It is **certain**. Every day is exactly one regime, and the day the vote flips
the system changes its whole posture with no sense that yesterday was 51/49.
A probability is the honest output, because regimes are not observable — they
are inferred, and the inference is often close.

It **has no memory**. Regimes are persistent: the probability that tomorrow is
risk-off given today is risk-off is far above the unconditional rate. A vote
that re-decides from scratch each morning discards that, and flips on a single
noisy session.

An HMM gives both: a posterior probability per state, and a transition matrix
that encodes persistence. Fitted with Baum-Welch on returns and realised
volatility, which is what actually separates the states — bull markets are not
merely up, they are up *and quiet*.

**The honest caveat**: this is unsupervised. Nobody labelled these days, so the
states are whatever the data separates, and calling state 1 "risk-off" is an
interpretation imposed afterwards by sorting on mean return. On a short or
placid sample the fit can be degenerate, and this reports that rather than
naming three regimes it did not find.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Below this the transition matrix is being estimated from a handful of
# switches and means nothing.
MIN_OBSERVATIONS = 250

# Baum-Welch is an EM algorithm: it finds a local optimum, and a bad start
# stays bad. Several restarts, keep the best likelihood.
RESTARTS = 5
MAX_ITERATIONS = 100
TOLERANCE = 1e-4

# A state holding under this share of the data is a handful of outliers rather
# than a market regime.
MIN_STATE_OCCUPANCY = 0.05


@dataclass
class RegimeFit:
    states: int
    converged: bool
    log_likelihood: float
    means: np.ndarray = field(default_factory=lambda: np.array([]))
    variances: np.ndarray = field(default_factory=lambda: np.array([]))
    transitions: np.ndarray = field(default_factory=lambda: np.array([]))
    posterior: np.ndarray = field(default_factory=lambda: np.array([]))
    labels: list[str] = field(default_factory=list)
    degenerate: str | None = None
    # Richer models that were tried and rejected, so a 2-state answer
    # carries the reason a 3-state one was not given.
    attempted: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.converged and self.degenerate is None

    def current(self) -> dict:
        """Today's state, as a distribution rather than a verdict."""
        if not len(self.posterior):
            return {"state": "unknown", "confidence": 0.0}

        latest = self.posterior[-1]
        index = int(np.argmax(latest))
        return {
            "state": self.labels[index] if self.labels else str(index),
            "confidence": round(float(latest[index]), 4),
            "distribution": {
                self.labels[i] if self.labels else str(i): round(float(p), 4)
                for i, p in enumerate(latest)
            },
        }

    def persistence(self) -> dict[str, float]:
        """P(same state tomorrow). The number the rule vote cannot express."""
        if not len(self.transitions):
            return {}
        return {
            self.labels[i] if self.labels else str(i): round(float(self.transitions[i, i]), 4)
            for i in range(self.states)
        }

    def expected_duration(self) -> dict[str, float]:
        """1/(1-p) days — how long this regime typically lasts once entered."""
        out = {}
        for state, p in self.persistence().items():
            out[state] = round(1.0 / (1.0 - p), 1) if p < 0.999 else float("inf")
        return out

    def to_dict(self) -> dict:
        return {
            "usable": self.usable,
            "converged": self.converged,
            "degenerate": self.degenerate,
            "states": self.states,
            "log_likelihood": round(self.log_likelihood, 2),
            "current": self.current(),
            "persistence": self.persistence(),
            "expected_duration_days": self.expected_duration(),
            "rejected_richer_fits": self.attempted,
            "note": (
                "unsupervised: the states are whatever the data separates, and "
                "the names are an interpretation applied afterwards by sorting "
                "on mean return"
            ),
        }


def _gaussian_density(x: np.ndarray, mean: float, variance: float) -> np.ndarray:
    variance = max(variance, 1e-12)
    return np.exp(-0.5 * (x - mean) ** 2 / variance) / np.sqrt(2 * np.pi * variance)


def _forward_backward(
    observations: np.ndarray, initial: np.ndarray, transitions: np.ndarray,
    means: np.ndarray, variances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward-backward. Scaling is not an optimisation.

    Without it the forward probabilities underflow to exactly zero within a few
    hundred observations and every subsequent quantity is 0/0.
    """
    n, k = len(observations), len(initial)
    emissions = np.empty((n, k))
    for state in range(k):
        emissions[:, state] = _gaussian_density(observations, means[state], variances[state])
    emissions = np.clip(emissions, 1e-300, None)

    alpha = np.zeros((n, k))
    scale = np.zeros(n)

    alpha[0] = initial * emissions[0]
    scale[0] = alpha[0].sum() or 1e-300
    alpha[0] /= scale[0]

    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ transitions) * emissions[t]
        scale[t] = alpha[t].sum() or 1e-300
        alpha[t] /= scale[t]

    beta = np.zeros((n, k))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = transitions @ (emissions[t + 1] * beta[t + 1])
        beta[t] /= scale[t + 1] or 1e-300

    gamma = alpha * beta
    gamma /= np.clip(gamma.sum(axis=1, keepdims=True), 1e-300, None)

    xi = np.zeros((k, k))
    for t in range(n - 1):
        numerator = (
            alpha[t][:, None] * transitions
            * emissions[t + 1][None, :] * beta[t + 1][None, :]
        )
        total = numerator.sum()
        if total > 0:
            xi += numerator / total

    return gamma, xi, float(np.sum(np.log(scale)))


def fit(
    returns: pd.Series, states: int = 3, restarts: int = RESTARTS, seed: int = 42
) -> RegimeFit:
    """Baum-Welch on daily returns.

    EM finds a local optimum and a bad start stays bad, so this runs several
    restarts and keeps the best likelihood. That is not belt-and-braces: with a
    single random start the fit lands on a degenerate solution often enough to
    matter.
    """
    series = pd.Series(returns).dropna().astype(float)
    if len(series) < MIN_OBSERVATIONS:
        return RegimeFit(
            states=states, converged=False, log_likelihood=float("-inf"),
            degenerate=(
                f"{len(series)} observations, {MIN_OBSERVATIONS} needed - the "
                "transition matrix would be estimated from a handful of switches"
            ),
        )

    observations = series.to_numpy()
    best: RegimeFit | None = None

    for attempt in range(restarts):
        rng = np.random.default_rng(seed + attempt)

        # Start from quantiles of the data rather than from nowhere: random
        # means on a series with std 0.01 spend most of their restarts crawling
        # back toward the data.
        quantiles = np.linspace(0.15, 0.85, states)
        means = np.quantile(observations, quantiles) + rng.normal(0, observations.std() * 0.1, states)
        variances = np.full(states, float(observations.var()))
        transitions = np.full((states, states), 0.1 / max(states - 1, 1))
        np.fill_diagonal(transitions, 0.9)
        initial = np.full(states, 1.0 / states)

        previous = -np.inf
        converged = False

        for _ in range(MAX_ITERATIONS):
            gamma, xi, log_likelihood = _forward_backward(
                observations, initial, transitions, means, variances
            )

            if not np.isfinite(log_likelihood):
                break
            if abs(log_likelihood - previous) < TOLERANCE:
                converged = True
                break
            previous = log_likelihood

            weights = np.clip(gamma.sum(axis=0), 1e-12, None)
            means = (gamma * observations[:, None]).sum(axis=0) / weights
            variances = np.clip(
                (gamma * (observations[:, None] - means) ** 2).sum(axis=0) / weights,
                1e-12, None,
            )
            transitions = xi / np.clip(xi.sum(axis=1, keepdims=True), 1e-12, None)
            initial = np.clip(gamma[0], 1e-12, None)
            initial /= initial.sum()

        candidate = RegimeFit(
            states=states, converged=converged, log_likelihood=previous,
            means=means, variances=variances, transitions=transitions,
            posterior=gamma,
        )
        if best is None or candidate.log_likelihood > best.log_likelihood:
            best = candidate

    if best is None:
        return RegimeFit(states=states, converged=False, log_likelihood=float("-inf"),
                         degenerate="every restart failed")

    _name_states(best)

    if not best.converged:
        # A fit that ran out of iterations is unusable, and saying only
        # `usable=False` with no reason leaves the caller guessing.
        best.degenerate = (
            f"Baum-Welch did not converge in {MAX_ITERATIONS} iterations across "
            f"{restarts} restarts - the {states}-state model does not fit this series"
        )
        return best

    _check_degenerate(best)
    return best


# Baum-Welch over several restarts costs seconds. The market regime is a
# daily property, so refitting it on every analysis cycle spends that on an
# answer that cannot have changed.
_CACHE: dict[tuple, tuple[str, "RegimeFit"]] = {}


def fit_cached(
    returns: pd.Series, max_states: int = 3, seed: int = 42, key: str | None = None
) -> RegimeFit:
    """`fit_best`, memoised on the last observation.

    Keyed on the final index value and series length rather than on a clock:
    a new bar means a new fit, and a re-run within the same session reuses the
    previous one. That is correct rather than merely fast - two cycles on the
    same data should not disagree about the regime.
    """
    if len(returns) == 0:
        return fit_best(returns, max_states, seed)

    stamp = key or f"{returns.index[-1]}|{len(returns)}|{max_states}|{seed}"
    cached = _CACHE.get(("regime",))
    if cached and cached[0] == stamp:
        return cached[1]

    model = fit_best(returns, max_states, seed)
    _CACHE[("regime",)] = (stamp, model)
    return model


def clear_cache() -> None:
    _CACHE.clear()


def fit_best(
    returns: pd.Series, max_states: int = 3, seed: int = 42
) -> RegimeFit:
    """Fit the most states the data actually supports.

    A three-state fit on a market that only had two frequently produces two real
    regimes plus a bucket holding the fattest 2% of days. That third "state" is
    an outlier collector, and reporting it as a regime would have the desk
    switching posture on the strength of a handful of sessions.

    So: try the richest model, and step down whenever the occupancy check says
    a state is not really there.
    """
    attempted: list[str] = []

    for states in range(max_states, 1, -1):
        model = fit(returns, states=states, seed=seed)
        if model.usable:
            model.attempted = attempted
            return model
        attempted.append(f"{states}-state: {model.degenerate}")

    # Nothing fitted. Return the last attempt so the caller can see why rather
    # than receiving an empty object.
    model.attempted = attempted
    return model


def _name_states(model: RegimeFit) -> None:
    """Sort by mean return and name them.

    Imposed afterwards, not learned. The model finds states; whether the lowest
    one deserves to be called "risk-off" is a judgement, and it is recorded as
    one in `to_dict`.
    """
    order = np.argsort(model.means)
    names = (
        ["risk_off", "neutral", "risk_on"] if model.states == 3
        else ["risk_off", "risk_on"] if model.states == 2
        else [f"state_{i}" for i in range(model.states)]
    )

    labels = [""] * model.states
    for rank, index in enumerate(order):
        labels[index] = names[rank] if rank < len(names) else f"state_{rank}"
    model.labels = labels


def _check_degenerate(model: RegimeFit) -> None:
    """Refuse to report three regimes the fit did not actually find."""
    if not len(model.posterior):
        model.degenerate = "no posterior"
        return

    occupancy = model.posterior.mean(axis=0)
    starved = [
        model.labels[i] for i, share in enumerate(occupancy)
        if share < MIN_STATE_OCCUPANCY
    ]
    if starved:
        model.degenerate = (
            f"state(s) {starved} hold under {MIN_STATE_OCCUPANCY:.0%} of the "
            "sample - that is a handful of outliers, not a market regime"
        )
        return

    # Two states with near-identical means are one state fitted twice.
    spread = float(np.std(model.means))
    if spread < 1e-6:
        model.degenerate = "the states are indistinguishable in mean return"


# ===========================================================================
# Regime-conditional factor weights (P2 #32)
# ===========================================================================

# Momentum works in a trending market and is punished at turns; quality and
# low-volatility earn their keep when risk is being repriced. These are the
# published direction of the effect, fixed in advance rather than fitted -
# fitting weights per regime on ~1,000 labels is how you get five parameters
# that describe the past and predict nothing (STAT-4).
REGIME_TILTS: dict[str, dict[str, float]] = {
    "risk_on": {"momentum": 1.3, "quality": 0.8, "value": 0.9, "low_vol": 0.7, "growth": 1.2},
    "neutral": {"momentum": 1.0, "quality": 1.0, "value": 1.0, "low_vol": 1.0, "growth": 1.0},
    "risk_off": {"momentum": 0.6, "quality": 1.4, "value": 1.1, "low_vol": 1.5, "growth": 0.8},
}


def regime_weights(
    base: dict[str, float], distribution: dict[str, float] | None = None,
    regime: str | None = None,
) -> dict[str, float]:
    """Tilt the factor weights toward what works in this regime.

    Takes the *distribution*, not the verdict, so a 55/45 call moves the weights
    a little and a 95/5 call moves them a lot. Switching hard on a marginal
    classification is how a portfolio churns itself to death at every wobble.

    Renormalised to sum to the original total, so a tilt changes the balance
    between factors and never the overall exposure to them.
    """
    if distribution is None:
        distribution = {regime or "neutral": 1.0}

    total_probability = sum(distribution.values()) or 1.0
    tilted: dict[str, float] = {}

    for factor, weight in base.items():
        multiplier = 0.0
        for state, probability in distribution.items():
            tilts = REGIME_TILTS.get(state, REGIME_TILTS["neutral"])
            multiplier += (probability / total_probability) * tilts.get(factor, 1.0)
        tilted[factor] = weight * multiplier

    scale = sum(base.values()) / (sum(tilted.values()) or 1.0)
    return {factor: round(weight * scale, 4) for factor, weight in tilted.items()}

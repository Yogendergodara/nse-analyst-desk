"""Portfolio construction (ALGORITHMS.md P0 #7, P1 #17, P2 #26).

The largest structural hole in the system until now. Everything upstream sized
positions *one at a time*: a risk budget per stock, an ATR-based stop, a
quantity. Nobody ever asked what the ten of them add up to.

That gap has a specific shape. Ten names each risking 1% of capital is not a
10% risk budget if six of them are the same bet — it is closer to 5% of
independent risk and 5% of one concentrated wager, and the day that wager goes
wrong all six move together. Per-position sizing cannot see this by
construction, because correlation is a property of the *set*.

Three pieces, in the order they apply:

**HRP** decides the split. It never inverts the covariance matrix, which is
the single reason mean-variance optimisers blow up out of sample: with 15
assets and 60 observations the estimated covariance is dominated by noise, and
inverting it amplifies exactly that noise into enormous confident weights.
López de Prado's recursive bisection uses only the ordering the correlation
tree gives, which is far more stable to estimate.

**Volatility targeting** scales the whole book so the *portfolio* runs at a
chosen volatility. Per-position vol control does not deliver this either: ten
positions each at 20% annualised is anywhere between 6% and 20% at the
portfolio level depending entirely on how correlated they are.

**A turnover penalty** stops rebalances that cannot pay for themselves. We have
modelled Indian transaction costs carefully from the beginning and never once
optimised against them — so a 0.4% improvement in theoretical weights would
happily incur 0.9% of round-trip costs to capture it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Annualised portfolio volatility the book is scaled toward. 15% is a middle
# setting for Indian equity: the NIFTY sits near 13-18% in ordinary conditions.
DEFAULT_VOL_TARGET = 0.15

# Never lever up. A vol target below realised volatility scales down; above it,
# scaling up would mean borrowing, which this product does not do and is not
# licensed to advise on.
MAX_LEVERAGE = 1.0

# A rebalance must beat its own cost by this multiple before it is worth doing.
# 1.0 would authorise trades with zero expected benefit after costs; the point
# is to require a margin over an estimate that is itself uncertain.
MIN_BENEFIT_MULTIPLE = 2.0

# No single name may hold more than this share of the book however good it
# looks. HRP concentrates in a low-variance asset when the estimate says to,
# and a variance estimate is not reliable enough to justify 40% of capital.
MAX_SINGLE_WEIGHT = 0.25

TRADING_DAYS = 252


# ===========================================================================
# Hierarchical Risk Parity
# ===========================================================================


def _inverse_variance_weights(covariance: pd.DataFrame) -> pd.Series:
    """The allocation within a cluster: more weight to the calmer asset."""
    variance = np.diag(covariance.to_numpy()).astype(float)
    variance = np.where(variance <= 0, np.nan, variance)
    inverse = 1.0 / variance
    total = np.nansum(inverse)
    if not np.isfinite(total) or total <= 0:
        return pd.Series(
            np.repeat(1.0 / len(covariance), len(covariance)), index=covariance.index
        )
    inverse = np.nan_to_num(inverse, nan=0.0)
    return pd.Series(inverse / total, index=covariance.index)


def _cluster_variance(covariance: pd.DataFrame, members: list[str]) -> float:
    """Variance of a sub-portfolio held at inverse-variance weights."""
    block = covariance.loc[members, members]
    weights = _inverse_variance_weights(block).to_numpy()
    return float(weights @ block.to_numpy() @ weights)


def quasi_diagonal_order(corr: pd.DataFrame) -> list[str]:
    """Order assets so similar ones sit next to each other.

    Single-linkage agglomeration, then a walk of the resulting tree. This is the
    step that makes the bisection meaningful: split an arbitrary list in half
    and the two halves are not two bets, they are two arbitrary mixtures.
    """
    symbols = list(corr.columns)
    if len(symbols) < 2:
        return symbols

    distance = np.sqrt(np.clip((1.0 - corr.to_numpy()) / 2.0, 0.0, None))
    np.fill_diagonal(distance, 0.0)

    # Each cluster is a list of symbol indices, kept in merge order.
    clusters: list[list[int]] = [[i] for i in range(len(symbols))]

    while len(clusters) > 1:
        best, best_distance = None, np.inf
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                # Single linkage: the closest pair across the two clusters.
                d = min(
                    distance[a][b] for a in clusters[i] for b in clusters[j]
                )
                if d < best_distance:
                    best, best_distance = (i, j), d

        if best is None:
            break
        i, j = best
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    return [symbols[i] for i in clusters[0]]


def hrp_weights(
    returns: pd.DataFrame, max_weight: float = MAX_SINGLE_WEIGHT
) -> pd.Series:
    """Hierarchical Risk Parity weights, summing to 1.

    No matrix inversion anywhere. That is the whole point: with 15 names and 60
    observations, an inverted covariance matrix is mostly amplified estimation
    error, and it produces the large confident weights that make mean-variance
    fail out of sample precisely when correlations matter most.
    """
    returns = returns.dropna(axis=1, how="all")
    symbols = list(returns.columns)

    if not symbols:
        return pd.Series(dtype=float)
    if len(symbols) == 1:
        return pd.Series([1.0], index=symbols)

    covariance = returns.cov()
    correlation = returns.corr().fillna(0.0)

    # A constant series has no variance and no correlation; it cannot be sized
    # by a risk method, so it is dropped rather than given a nonsense weight.
    usable = [s for s in symbols if covariance.loc[s, s] > 0]
    if len(usable) < 2:
        return pd.Series(
            np.repeat(1.0 / len(symbols), len(symbols)), index=symbols
        )
    covariance = covariance.loc[usable, usable]
    correlation = correlation.loc[usable, usable]

    ordered = quasi_diagonal_order(correlation)
    weights = pd.Series(1.0, index=ordered)

    # Recursive bisection: split, measure each half's variance, and give more
    # to the calmer half.
    stack: list[list[str]] = [ordered]
    while stack:
        group = stack.pop()
        if len(group) <= 1:
            continue

        half = len(group) // 2
        left, right = group[:half], group[half:]

        left_variance = _cluster_variance(covariance, left)
        right_variance = _cluster_variance(covariance, right)
        total = left_variance + right_variance
        alpha = 1.0 - left_variance / total if total > 0 else 0.5

        weights[left] *= alpha
        weights[right] *= 1.0 - alpha
        stack.extend([left, right])

    weights = weights.reindex(symbols).fillna(0.0)
    return cap_weights(weights / weights.sum(), max_weight)


def cap_weights(weights: pd.Series, max_weight: float = MAX_SINGLE_WEIGHT) -> pd.Series:
    """Cap any single position, redistributing the excess to the rest.

    A variance estimate from 60 observations is not reliable enough to justify
    putting 40% of the book in one name, however calm that name has looked.

    Water-filling, with the capped names *frozen*. The obvious version - cap the
    offenders, spread the excess over everyone still under the line - oscillates:
    a name pinned at the cap is under it by definition, so the next pass hands
    it the excess straight back. A cap of 0.25 on weights of 0.9/0.05/0.05
    settles at 0.25/0.375/0.375, which honours nothing.
    """
    if weights.empty or max_weight >= 1.0:
        return weights

    total = float(weights.sum())
    if total <= 0:
        return weights

    if len(weights) * max_weight < 1.0 - 1e-12:
        # The cap cannot be satisfied: with n names, nothing sums to 1 while
        # every weight stays under 1/n. Equal weight is the closest feasible
        # book, and saying so beats silently returning uncapped weights.
        log.warning(
            "a %.0f%% cap is unreachable across %d names - falling back to equal weight",
            max_weight * 100, len(weights),
        )
        return pd.Series(1.0 / len(weights), index=weights.index)

    capped = weights / total
    frozen: set = set()

    for _ in range(len(weights) + 1):
        over = [s for s in capped.index if s not in frozen and capped[s] > max_weight]
        if not over:
            break

        frozen.update(over)
        capped[over] = max_weight

        free = [s for s in capped.index if s not in frozen]
        remaining = 1.0 - max_weight * len(frozen)
        free_total = float(capped[free].sum()) if free else 0.0

        if not free or remaining <= 0 or free_total <= 0:
            break
        # Rescale only the unfrozen names into the space that is left.
        capped[free] = capped[free] * remaining / free_total

    return capped


# ===========================================================================
# Volatility targeting
# ===========================================================================


def portfolio_volatility(returns: pd.DataFrame, weights: pd.Series) -> float:
    """Annualised volatility of the weighted book.

    Uses the full covariance, not the weighted average of individual
    volatilities: the difference between those two numbers *is* the
    diversification, and it is the entire reason for building a portfolio
    rather than a list.
    """
    shared = [s for s in weights.index if s in returns.columns]
    if not shared:
        return 0.0

    aligned = weights.loc[shared].to_numpy()
    covariance = returns[shared].cov().to_numpy()
    variance = float(aligned @ covariance @ aligned)
    return float(np.sqrt(max(variance, 0.0)) * np.sqrt(TRADING_DAYS))


@dataclass
class ScaledBook:
    weights: pd.Series
    gross_exposure: float
    realised_vol: float
    target_vol: float
    scale: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "weights": {k: round(float(v), 4) for k, v in self.weights.items()},
            "gross_exposure": round(self.gross_exposure, 4),
            "realised_vol": round(self.realised_vol, 4),
            "target_vol": round(self.target_vol, 4),
            "scale": round(self.scale, 4),
            "reason": self.reason,
        }


def target_volatility(
    weights: pd.Series, returns: pd.DataFrame,
    target: float = DEFAULT_VOL_TARGET, max_leverage: float = MAX_LEVERAGE,
) -> ScaledBook:
    """Scale the whole book toward a portfolio volatility.

    Per-position vol control does not achieve this: ten positions each at 20%
    annualised land anywhere between roughly 6% and 20% at the portfolio level,
    entirely depending on how correlated they turn out to be.

    Scaling *down* is always allowed. Scaling *up* is capped at 1.0 — going
    above it means leverage, which this product does not do and is not licensed
    to advise on.
    """
    realised = portfolio_volatility(returns, weights)

    if realised <= 1e-9:
        return ScaledBook(
            weights=weights, gross_exposure=float(weights.sum()),
            realised_vol=realised, target_vol=target, scale=1.0,
            reason="no measurable volatility - the book is left unscaled",
        )

    raw_scale = target / realised
    scale = min(raw_scale, max_leverage)

    if raw_scale > max_leverage:
        reason = (
            f"realised {realised:.1%} is below the {target:.1%} target, but the "
            f"book is not levered up: exposure held at {max_leverage:.0%}"
        )
    elif scale < 1.0:
        reason = (
            f"realised {realised:.1%} exceeds the {target:.1%} target - "
            f"exposure cut to {scale:.0%}"
        )
    else:
        reason = f"realised {realised:.1%} is at the {target:.1%} target"

    return ScaledBook(
        weights=weights * scale, gross_exposure=float((weights * scale).sum()),
        realised_vol=realised, target_vol=target, scale=scale, reason=reason,
    )


# ===========================================================================
# Cost-aware rebalancing
# ===========================================================================


@dataclass
class RebalancePlan:
    trades: dict[str, float] = field(default_factory=dict)
    turnover: float = 0.0
    cost_pct: float = 0.0
    expected_benefit_pct: float = 0.0
    worth_doing: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "trades": {k: round(v, 4) for k, v in self.trades.items()},
            "turnover": round(self.turnover, 4),
            "cost_pct": round(self.cost_pct, 4),
            "expected_benefit_pct": round(self.expected_benefit_pct, 4),
            "worth_doing": self.worth_doing,
            "reason": self.reason,
        }


def plan_rebalance(
    current: pd.Series, target: pd.Series,
    expected_benefit_pct: float = 0.0,
    round_trip_cost_pct: float = 0.6,
    min_benefit_multiple: float = MIN_BENEFIT_MULTIPLE,
    no_trade_band: float = 0.02,
) -> RebalancePlan:
    """Decide whether a rebalance pays for itself.

    We have modelled Indian transaction costs carefully since the start and
    never optimised against them. Without this a 0.4% improvement in
    theoretical weights happily incurs 0.9% of round-trip cost to capture it,
    and the optimiser reports success.

    The no-trade band matters as much as the total: weights drift constantly by
    a few basis points, and trading every drift is how a strategy pays its
    entire edge to the exchange.
    """
    symbols = sorted(set(current.index) | set(target.index))
    current = current.reindex(symbols).fillna(0.0)
    target = target.reindex(symbols).fillna(0.0)

    delta = target - current
    # Ignore drift inside the band. Not "round it away" - the position simply
    # is not traded, and the residual carries into the next rebalance.
    traded = delta.where(delta.abs() >= no_trade_band, 0.0)

    turnover = float(traded.abs().sum())
    cost = turnover * round_trip_cost_pct / 2.0        # one-way on each leg

    if turnover <= 0:
        return RebalancePlan(
            turnover=0.0, cost_pct=0.0,
            expected_benefit_pct=expected_benefit_pct,
            worth_doing=False,
            reason=f"every drift is inside the {no_trade_band:.0%} no-trade band",
        )

    worth = expected_benefit_pct >= cost * min_benefit_multiple

    if worth:
        reason = (
            f"expected {expected_benefit_pct:.2f}% clears {min_benefit_multiple:.0f}x "
            f"the {cost:.2f}% cost of {turnover:.0%} turnover"
        )
    else:
        reason = (
            f"expected {expected_benefit_pct:.2f}% does not clear "
            f"{min_benefit_multiple:.0f}x the {cost:.2f}% cost of {turnover:.0%} "
            "turnover - holding"
        )

    return RebalancePlan(
        trades={s: float(v) for s, v in traded.items() if v != 0.0},
        turnover=turnover, cost_pct=cost,
        expected_benefit_pct=expected_benefit_pct,
        worth_doing=worth, reason=reason,
    )


# ===========================================================================
# The whole thing
# ===========================================================================


@dataclass
class Allocation:
    weights: dict[str, float]
    scaled: ScaledBook | None
    rebalance: RebalancePlan | None
    method: str
    diagnostics: dict

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "scaling": self.scaled.to_dict() if self.scaled else None,
            "rebalance": self.rebalance.to_dict() if self.rebalance else None,
            "diagnostics": self.diagnostics,
        }


def allocate(
    returns: pd.DataFrame,
    current: pd.Series | None = None,
    target_vol: float = DEFAULT_VOL_TARGET,
    max_weight: float = MAX_SINGLE_WEIGHT,
    expected_benefit_pct: float = 0.0,
) -> Allocation:
    """HRP, then volatility targeting, then a cost check.

    Falls back to equal weight when there is not enough history to estimate a
    covariance. Equal weight is a respectable default and an honest one; a
    covariance from twenty observations is neither.
    """
    returns = returns.dropna(axis=1, how="all")
    symbols = list(returns.columns)

    if not symbols:
        return Allocation({}, None, None, "none", {"reason": "no candidates"})

    if len(returns) < 30:
        weights = pd.Series(1.0 / len(symbols), index=symbols)
        method = "equal_weight"
        diagnostics = {
            "reason": (
                f"{len(returns)} observations is too few to estimate a covariance; "
                "equal weight is an honest default, an unstable covariance is not"
            )
        }
    else:
        weights = hrp_weights(returns, max_weight=max_weight)
        method = "hrp"
        equal = pd.Series(1.0 / len(symbols), index=symbols)
        diagnostics = {
            "effective_positions": round(effective_positions(weights), 2),
            "concentration": round(float((weights ** 2).sum()), 4),
            "vol_vs_equal_weight": round(
                portfolio_volatility(returns, weights)
                - portfolio_volatility(returns, equal),
                4,
            ),
        }

    scaled = target_volatility(weights, returns, target=target_vol)

    plan = None
    if current is not None:
        plan = plan_rebalance(
            current, scaled.weights, expected_benefit_pct=expected_benefit_pct
        )
        if not plan.worth_doing:
            # Keeping the book is the decision, so report the book we are
            # keeping rather than the one we declined to buy.
            return Allocation(
                weights={s: float(v) for s, v in current.items()},
                scaled=scaled, rebalance=plan, method=method,
                diagnostics={**diagnostics, "held": True},
            )

    return Allocation(
        weights={s: float(v) for s, v in scaled.weights.items()},
        scaled=scaled, rebalance=plan, method=method, diagnostics=diagnostics,
    )


def effective_positions(weights: pd.Series) -> float:
    """1 / sum(w^2) — how many independent positions the book really holds.

    Ten names at 10% each gives 10. Ten names where one is 60% gives about 2.6,
    which is the number that should be reported to anyone who thinks they are
    diversified.
    """
    total = float((weights ** 2).sum())
    return 1.0 / total if total > 0 else 0.0

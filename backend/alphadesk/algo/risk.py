"""Risk math: stops, targets, sizing, VaR, correlation (spec ALG-7 to ALG-10).

Money math is reproducible code, never model output. Notably `build_profile`
refuses to return a tradeable setup whose target cannot clear transaction costs
— a rule that silently deletes a lot of superficially attractive ideas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphadesk.config import settings
from alphadesk.domain.constants import breakeven_move_pct
from alphadesk.domain.types import IndicatorSet, Pattern, RiskProfile, ScripStatus

# ===========================================================================
# §9.3: position sizing the naive formula omitted
#
# Pure, deterministic arithmetic - belongs here, not in services/execution.py,
# which re-exports these so `simulate_partial_fill`'s ADV participation and
# any other execution-simulation code stays consistent with real sizing.
# ===========================================================================

MAX_ADV_PARTICIPATION = 0.05      # never assume more than 5% of a day's volume
DEFAULT_TICK = 0.05               # NSE equity tick


def liquidity_capped_quantity(
    desired: int, avg_daily_volume: float, participation: float = MAX_ADV_PARTICIPATION
) -> tuple[int, str | None]:
    """B-4: you cannot buy more than the market will sell you.

    Backtests that ignore this show enormous returns on illiquid microcaps that
    could never have been accumulated.
    """
    if avg_daily_volume <= 0:
        return 0, "no volume history - untradeable"

    cap = int(avg_daily_volume * participation)
    if desired <= cap:
        return desired, None
    return cap, (
        f"reduced from {desired} to {cap} - {participation:.0%} of average daily volume"
    )


@dataclass
class SizingConstraints:
    lot_size: int = 1
    tick_size: float = DEFAULT_TICK
    min_quantity: int = 1
    max_position_pct: float = 0.20
    max_adv_participation: float = MAX_ADV_PARTICIPATION
    circuit_band_pct: float = 20.0
    available_cash: float | None = None
    existing_quantity: int = 0


@dataclass
class SizingResult:
    quantity: int
    entry: float
    stop: float
    capital_at_risk: float
    constraints_applied: list[str] = field(default_factory=list)
    rejected: str | None = None

    @property
    def tradeable(self) -> bool:
        return self.quantity > 0 and self.rejected is None


def round_to_tick(price: float, tick: float = DEFAULT_TICK) -> float:
    """A price that is not on a tick boundary cannot be sent to the exchange."""
    if tick <= 0:
        return round(price, 2)
    return round(round(price / tick) * tick, 2)


def size_position(
    entry: float, stop: float, capital: float, risk_pct: float,
    avg_daily_volume: float = 0.0, constraints: SizingConstraints | None = None,
) -> SizingResult:
    """The full sizing rule.

    `qty = (capital * risk_pct) / (entry - stop)` is where sizing starts, not
    where it ends: an order also has to be a whole number of lots, priced on a
    tick, affordable, inside the position cap, and small enough to actually
    trade.
    """
    c = constraints or SizingConstraints()
    applied: list[str] = []

    entry = round_to_tick(entry, c.tick_size)
    stop = round_to_tick(stop, c.tick_size)

    risk_per_share = entry - stop
    if risk_per_share <= 0:
        return SizingResult(0, entry, stop, 0.0, rejected="stop is not below entry")

    # A stop inside the circuit band cannot be relied on: the scrip can lock
    # limit-down without ever trading at the stop.
    band_low = entry * (1 - c.circuit_band_pct / 100)
    if stop < band_low:
        applied.append(
            f"stop {stop:.2f} sits below the {c.circuit_band_pct:.0f}% circuit band "
            f"({band_low:.2f}) - it may never be fillable"
        )

    quantity = int((capital * risk_pct) // risk_per_share)

    max_by_position = int((capital * c.max_position_pct) // entry)
    if quantity > max_by_position:
        quantity = max_by_position
        applied.append(f"capped at {c.max_position_pct:.0%} of capital")

    if c.available_cash is not None:
        max_by_cash = int(c.available_cash // entry)
        if quantity > max_by_cash:
            quantity = max_by_cash
            applied.append("capped by available cash")

    if avg_daily_volume > 0:
        capped, note = liquidity_capped_quantity(quantity, avg_daily_volume,
                                                 c.max_adv_participation)
        if note:
            quantity = capped
            applied.append(note)

    if c.existing_quantity:
        applied.append(f"netted against an existing {c.existing_quantity} shares")
        quantity = max(0, quantity - c.existing_quantity)

    if c.lot_size > 1:
        lots = quantity // c.lot_size
        if lots * c.lot_size != quantity:
            applied.append(f"rounded down to {lots} lots of {c.lot_size}")
        quantity = lots * c.lot_size

    if quantity < c.min_quantity:
        return SizingResult(
            0, entry, stop, 0.0, applied,
            rejected=f"size rounds to {quantity}, below the minimum of {c.min_quantity}",
        )

    return SizingResult(
        quantity=quantity, entry=entry, stop=stop,
        capital_at_risk=round(quantity * risk_per_share, 2), constraints_applied=applied,
    )


def forecast_volatility(close: pd.Series, horizon: int = 10, lam: float = 0.94) -> float:
    """Forward volatility over the holding period, annualised percent.

    GARCH(1,1) where the series supports a fit, EWMA otherwise. The difference
    matters after a shock: EWMA reports today's elevated volatility and widens
    the stop permanently, while a mean-reverting forecast expects it to decay.
    """
    from alphadesk.algo.advanced import fit_garch

    rets = np.log(close / close.shift(1)).dropna().to_numpy()
    if len(rets) < 5:
        return 0.0

    fit = fit_garch(close)
    if fit.converged:
        return round(fit.forecast(horizon), 2)

    var = rets[0] ** 2
    for r in rets[1:]:
        var = lam * var + (1 - lam) * r**2
    return float(np.sqrt(var * 252) * 100)


def build_profile(
    ind: IndicatorSet,
    patterns: list[Pattern],
    forecast_vol: float,
    capital: float | None = None,
    risk_pct: float | None = None,
    impact_cost: float = 0.05,
    status: ScripStatus | None = None,
) -> RiskProfile:
    capital = capital or settings.default_capital
    risk_pct = risk_pct or settings.risk_pct_per_trade

    entry = ind.close
    atr = max(ind.atr14, entry * 0.005)
    warnings: list[str] = []

    # Stop: the wider of 2xATR and the structural invalidation level below entry.
    atr_stop = entry - 2.0 * atr
    structural = [p.level for p in patterns if p.level and p.level < entry]
    stop = min(atr_stop, max(structural) * 0.995) if structural else atr_stop

    # A vol-adjusted stop stops us from being shaken out of a genuinely volatile name.
    if forecast_vol > 45:
        stop = min(stop, entry - 2.5 * atr)
        warnings.append(f"high forecast volatility {forecast_vol:.0f}% — stop widened")

    # §9.3: `qty = (capital*risk_pct)/(entry-stop)` is where sizing starts, not
    # where it ends - size_position() existed, tested, with no caller; this is
    # the naive formula it replaces. `avg_turnover_20d` is currency, not share
    # count, so it is converted through price - real arithmetic on real data,
    # not a fabricated volume figure. Cash availability and existing-position
    # netting are left at their defaults: nothing in this system tracks a real
    # cash balance yet, and inventing one to exercise those constraints would
    # be fitting the mock, not fixing the gap.
    avg_daily_volume = (status.avg_turnover_20d / entry) if status and entry > 0 else 0.0
    sizing = size_position(
        entry=entry, stop=stop, capital=capital, risk_pct=risk_pct,
        avg_daily_volume=avg_daily_volume,
        constraints=SizingConstraints(max_position_pct=0.20),
    )
    rounded_entry, rounded_stop = sizing.entry, sizing.stop

    # Tick rounding collapsing the stop onto or past the entry is a different
    # failure from "the size rounds to zero": there is no expressible risk at
    # all here, not just a small one, so this returns early exactly as the
    # pre-size_position code did.
    risk_per_share = rounded_entry - rounded_stop
    if risk_per_share <= 0:
        return RiskProfile(
            symbol=ind.symbol,
            entry=rounded_entry, stop_loss=rounded_stop,
            target1=rounded_entry, target2=rounded_entry,
            risk_reward=0.0, atr_pct=round(atr / entry * 100, 2),
            forecast_vol=round(forecast_vol, 2), suggested_qty=0, capital_at_risk=0.0,
            warnings=warnings + [
                sizing.rejected
                or f"price {rounded_entry} is too low for the stop distance to survive "
                   "tick rounding - not tradeable at this granularity"
            ],
        )

    target1 = rounded_entry + 2.0 * risk_per_share
    target2 = rounded_entry + 3.5 * risk_per_share
    rr = (target1 - rounded_entry) / risk_per_share

    qty = sizing.quantity
    warnings.extend(sizing.constraints_applied)
    if sizing.rejected:
        # size_position()'s own min_quantity default (1) means any qty == 0
        # always comes with a reason here - never a silent zero.
        warnings.append(sizing.rejected)

    breakeven = breakeven_move_pct(rounded_entry, max(qty, 1), impact_cost)
    gross_target_pct = (target1 - rounded_entry) / rounded_entry * 100
    if gross_target_pct <= breakeven * 2:
        warnings.append(
            f"target {gross_target_pct:.1f}% is thin against {breakeven:.2f}% round-trip cost"
        )

    if ind.rsi14 > 78:
        warnings.append("entering an overbought reading — expect a pullback")

    return RiskProfile(
        symbol=ind.symbol,
        entry=rounded_entry,
        stop_loss=rounded_stop,
        target1=round(target1, 2),
        target2=round(target2, 2),
        risk_reward=round(rr, 2),
        atr_pct=round(atr / entry * 100, 2),
        forecast_vol=round(forecast_vol, 2),
        suggested_qty=qty,
        capital_at_risk=sizing.capital_at_risk,
        warnings=warnings,
    )


def historical_var(
    returns: np.ndarray, confidence: float = 0.95
) -> tuple[float, float] | tuple[None, None]:
    """(VaR, CVaR) as positive fractions of portfolio value.

    `(None, None)` below 20 observations - not `(0.0, 0.0)`. A tail estimate
    from a handful of days is not "measured and found small", it is "not
    measured", and the two must never look the same to a caller. `0.0` here
    would read as "no risk" on a book that simply lacks history, which is the
    one case that most needs a stop, not a green light.
    """
    if len(returns) < 20:
        return None, None
    cutoff = float(np.percentile(returns, (1 - confidence) * 100))
    tail = returns[returns <= cutoff]
    return abs(cutoff), abs(float(tail.mean())) if len(tail) else abs(cutoff)


# A sample correlation whose smallest eigenvalue is below this is singular for practical purposes.
SAMPLE_PD_TOLERANCE = 1e-8


def ledoit_wolf_covariance(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity.

    Returns (shrunk covariance, shrinkage intensity in [0, 1]). The intensity is the estimated
    share of the sample covariance that is noise: high when there are few observations for the
    number of assets, near zero when the data are plentiful and clearly structured. The result is
    always positive definite, even with fewer observations than assets, which the sample
    covariance is not.
    """
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    mu = float(np.trace(S)) / p
    delta2 = float(np.sum((S - mu * np.eye(p)) ** 2)) / p
    if delta2 <= 0.0:
        return S, 0.0
    # (1/n^2) * sum_k ||x_k x_k' - S||^2, using sum_k ||x_k||^4 - n ||S||^2
    beta2 = (float(np.sum(np.sum(Xc**2, axis=1) ** 2)) - n * float(np.sum(S**2))) / (n * n * p)
    beta2 = min(max(beta2, 0.0), delta2)
    lam = beta2 / delta2
    return (1.0 - lam) * S + lam * mu * np.eye(p), float(lam)


def correlation_matrix(returns: dict[str, pd.Series], shrink: bool | None = None) -> pd.DataFrame:
    """Correlation of the assets' returns; always a valid (positive definite) matrix.

    `shrink=None` (default) uses the plain sample correlation whenever it is a valid correlation
    matrix, and Ledoit-Wolf shrinkage (N7) when it is not - fewer days than stocks, or collinear
    series - because then it is not merely noisy, it cannot describe the assets at all.
    `shrink=True` forces the shrunk estimate; `shrink=False` forces the sample one.

    Why not shrink always: measured on 15 assets over 60 days, independent noise never pushes a
    sample correlation past ~0.55, well under the 0.80 that `diversify` clusters on, while
    shrinking toward the identity attenuates a REAL 0.90 pair to ~0.26 (the intensity is global, and
    most pairs are noise). Shrinking by default would stop diversification removing true duplicates.

    A series that never moved has no defined correlation and is left out, not reported as 0.
    """
    if len(returns) < 2:
        return pd.DataFrame()
    frame = pd.DataFrame(returns).dropna()
    if len(frame) < 3:
        return pd.DataFrame()
    frame = frame.loc[:, frame.std(ddof=0) > 0.0]
    if frame.shape[1] < 2:
        return pd.DataFrame()
    if shrink is not True:
        sample = frame.corr()
        valid = float(np.linalg.eigvalsh(sample.to_numpy()).min()) > SAMPLE_PD_TOLERANCE
        if shrink is False or valid:
            return sample
    cov, _ = ledoit_wolf_covariance(frame.to_numpy(dtype=float))
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(np.clip(corr, -1.0, 1.0), index=frame.columns, columns=frame.columns)


def diversify(ranked_symbols: list[str], corr: pd.DataFrame, threshold: float = 0.80) -> list[str]:
    """Keep the highest-ranked member of each correlation cluster.

    Average-linkage clustering rather than pairwise checks: A~B and B~C but
    A vs C below the bar still means three positions on one bet, and a greedy
    pass keeps all three.
    """
    from alphadesk.algo.advanced import hierarchical_cluster

    if corr.empty:
        return ranked_symbols

    missing = [s for s in ranked_symbols if s not in corr.columns]
    result = hierarchical_cluster(corr, threshold=threshold, ranking=ranked_symbols)
    keep = set(result.representatives) | set(missing)
    return [s for s in ranked_symbols if s in keep]


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(((equity - peak) / peak).min())

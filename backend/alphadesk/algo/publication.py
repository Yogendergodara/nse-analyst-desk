"""Publication gates and portfolio risk limits (GAPS R-1 … R-7, §9.4).

Two things were missing at opposite ends of the pipeline.

**R-1 … R-7.** The actions BUY / ACCUMULATE / WATCH / AVOID existed only as
numeric thresholds in code. There was no definition a user could hold the system
to, no minimum data-completeness bar, no stale-data veto, and no explicit
"insufficient data" state — so a symbol with three missing sessions and no news
could be published with the same confidence as one with complete history.

**§9.4.** The risk engine computed VaR and concentration but could not stop
anything: there was no portfolio-level maximum loss, and no kill switch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum

import numpy as np

log = logging.getLogger(__name__)

# R-2 … R-4: publication bars
MIN_CONVICTION_TO_PUBLISH = 45.0
MIN_DATA_COMPLETENESS = 0.95
MAX_DATA_AGE_MINUTES = 30           # a live tick during a session
# A daily bar is judged in sessions. One session of vendor end-of-day lag is normal;
# more than that means the feed has stopped, not that the market is quiet.
DAILY_BAR_MAX_LAG_SESSIONS = 1
MIN_ANALYST_COVERAGE = 3

# 9.4: portfolio limits
MAX_PORTFOLIO_DRAWDOWN = -15.0      # percent, peak to trough
MAX_DAILY_LOSS = -5.0
MAX_VAR_95 = 4.0
MAX_SECTOR_CONCENTRATION = 40.0
MAX_SINGLE_POSITION = 25.0


class Action(StrEnum):
    BUY = "BUY"
    ACCUMULATE = "ACCUMULATE"
    WATCH = "WATCH"
    AVOID = "AVOID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"   # R-5: explicitly not a WATCH


ACTION_DEFINITIONS: dict[Action, dict] = {
    Action.BUY: {
        "meaning": "Conviction is high and the setup is actionable now.",
        "conviction": ">= 75",
        "implies": "enter at the stated entry zone, size at the stated quantity",
        "requires": "risk-reward at or above the floor, no hard veto, full data",
    },
    Action.ACCUMULATE: {
        "meaning": "The case is sound but not compelling enough for a full position.",
        "conviction": "60 to 74",
        "implies": "build gradually; a partial position is appropriate",
        "requires": "same gates as BUY",
    },
    Action.WATCH: {
        "meaning": "Interesting, but something specific is missing or unfavourable.",
        "conviction": "45 to 59, or a soft veto",
        "implies": "no position; wait for the named condition to change",
        "requires": "the blocking condition is always stated",
    },
    Action.AVOID: {
        "meaning": "A hard veto applies, or conviction is genuinely low.",
        "conviction": "< 45, or any hard veto",
        "implies": "do not enter; exit if held",
        "requires": "the veto reason is always stated",
    },
    Action.INSUFFICIENT_DATA: {
        "meaning": "No view was formed because the inputs did not support one.",
        "conviction": "not computed",
        "implies": "nothing - this is an absence of a recommendation, not a weak one",
        "requires": "the specific data problem is always stated",
    },
}


# ===========================================================================
# R-3 / R-4: data readiness
# ===========================================================================


@dataclass
class DataReadiness:
    symbol: str
    completeness: float
    bars_available: int
    last_bar_age_minutes: float | None
    analyst_coverage: int
    has_fundamentals: bool
    has_news: bool
    problems: list[str] = field(default_factory=list)

    @property
    def publishable(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "completeness": round(self.completeness, 4),
            "bars_available": self.bars_available,
            "last_bar_age_minutes": self.last_bar_age_minutes,
            "analyst_coverage": self.analyst_coverage,
            "publishable": self.publishable, "problems": self.problems,
        }


def assess_readiness(
    symbol: str, completeness: float, bars_available: int,
    last_bar_ts: datetime | None, analyst_coverage: int,
    has_fundamentals: bool = True, has_news: bool = True,
    market_open: bool = True, now: datetime | None = None,
    min_bars: int = 210, daily_bars: bool = False,
) -> DataReadiness:
    """R-3 / R-4. A recommendation is only as good as the data under it.

    `daily_bars=True` means `last_bar_ts` is the stamp of a DAILY candle (midnight), as
    in the cycle. Its age in minutes is meaningless - from 09:15 every daily bar is
    hours "old" - so it is judged against the last completed trading session instead.
    """
    now = now or datetime.now(timezone.utc)
    problems: list[str] = []

    if completeness < MIN_DATA_COMPLETENESS:
        problems.append(
            f"price history is {completeness:.1%} complete, below the "
            f"{MIN_DATA_COMPLETENESS:.0%} bar"
        )
    if bars_available < min_bars:
        problems.append(
            f"{bars_available} bars available, {min_bars} needed for a 200-period average"
        )

    age = None
    if last_bar_ts is not None:
        if daily_bars:
            from alphadesk.domain.constants import (
                IST, ensure_aware, last_completed_session, trading_days_between,
            )

            from alphadesk.domain.constants import calendar_covers

            bar_day = ensure_aware(last_bar_ts).astimezone(IST).date()
            expected = last_completed_session(now)
            if not calendar_covers(expected):
                # Without the year's holiday list a missing bar cannot be told from a
                # holiday. Refuse, and say why, rather than guess a session count.
                problems.append(
                    f"trading calendar has no holiday data for {expected.year}: "
                    "data staleness cannot be judged"
                )
            behind = trading_days_between(bar_day, expected)
            age = round((now - ensure_aware(last_bar_ts)).total_seconds() / 60, 1)
            if calendar_covers(expected) and behind > DAILY_BAR_MAX_LAG_SESSIONS:
                problems.append(
                    f"latest daily bar is {bar_day} but the last completed session was "
                    f"{expected} ({behind} sessions behind, limit {DAILY_BAR_MAX_LAG_SESSIONS})"
                )
        else:
            if last_bar_ts.tzinfo is None:
                last_bar_ts = last_bar_ts.replace(tzinfo=timezone.utc)
            age = round((now - last_bar_ts).total_seconds() / 60, 1)
            # R-3: publishing a live recommendation on a stale price is the quiet
            # failure that follows every vendor outage.
            if market_open and age > MAX_DATA_AGE_MINUTES:
                problems.append(f"latest price is {age:.0f} minutes old while the market is open")
    else:
        problems.append("no price data at all")

    if analyst_coverage < MIN_ANALYST_COVERAGE:
        problems.append(
            f"only {analyst_coverage} of 5 analysts returned a view "
            f"(need {MIN_ANALYST_COVERAGE})"
        )
    if not has_fundamentals:
        problems.append("no fundamental data")

    return DataReadiness(
        symbol=symbol, completeness=completeness, bars_available=bars_available,
        last_bar_age_minutes=age, analyst_coverage=analyst_coverage,
        has_fundamentals=has_fundamentals, has_news=has_news, problems=problems,
    )


# ===========================================================================
# R-1 / R-2 / R-6: the publication gate
# ===========================================================================


@dataclass
class PublicationDecision:
    action: Action
    conviction: float
    reason: str
    blocked_by: str | None = None
    definition: dict = field(default_factory=dict)
    market_note: str | None = None

    @property
    def actionable(self) -> bool:
        return self.action in (Action.BUY, Action.ACCUMULATE)


def decide_publication(
    conviction: float, readiness: DataReadiness, veto_reason: str | None = None,
    risk_reward: float | None = None, min_risk_reward: float = 1.8,
    market_status: str = "open", portfolio_halted: bool = False,
) -> PublicationDecision:
    """One gate every recommendation passes through, in a fixed order."""
    # R-5: missing data is its own state, not a weak recommendation.
    if not readiness.publishable:
        return PublicationDecision(
            Action.INSUFFICIENT_DATA, 0.0,
            "no view formed: " + "; ".join(readiness.problems),
            blocked_by="data_readiness",
            definition=ACTION_DEFINITIONS[Action.INSUFFICIENT_DATA],
        )

    if portfolio_halted:
        return PublicationDecision(
            Action.WATCH, conviction,
            "portfolio kill switch is active - no new entries are being published",
            blocked_by="kill_switch", definition=ACTION_DEFINITIONS[Action.WATCH],
        )

    if veto_reason:
        return PublicationDecision(
            Action.AVOID, conviction, veto_reason, blocked_by="hard_veto",
            definition=ACTION_DEFINITIONS[Action.AVOID],
        )

    if risk_reward is not None and risk_reward < min_risk_reward:
        return PublicationDecision(
            Action.WATCH, conviction,
            f"risk-reward {risk_reward:.2f} is below the {min_risk_reward} floor",
            blocked_by="risk_reward", definition=ACTION_DEFINITIONS[Action.WATCH],
        )

    # R-2: below the floor there is no recommendation, only a watch.
    if conviction < MIN_CONVICTION_TO_PUBLISH:
        return PublicationDecision(
            Action.AVOID if conviction < 35 else Action.WATCH, conviction,
            f"conviction {conviction:.1f} is below the {MIN_CONVICTION_TO_PUBLISH:.0f} "
            "publication floor",
            blocked_by="conviction",
            definition=ACTION_DEFINITIONS[Action.WATCH],
        )

    action = (
        Action.BUY if conviction >= 75
        else Action.ACCUMULATE if conviction >= 60
        else Action.WATCH
    )

    # One decimal, not zero. At `:.0f` a conviction of 59.6 prints as "60" -
    # the exact ACCUMULATE threshold - next to a WATCH verdict, and the reader
    # is left staring at what looks like a contradiction.
    if action is Action.WATCH:
        return PublicationDecision(
            action=action, conviction=conviction,
            reason=(
                f"conviction {conviction:.1f} clears the publication floor but is "
                f"below the {60:.0f} needed to act on - worth watching, not buying"
            ),
            definition=ACTION_DEFINITIONS[action],
            market_note=(
                f"market is {market_status} - levels apply to the next session"
                if market_status != "open" else None
            ),
        )

    # R-6: a level computed on a closed market is a plan for the next session,
    # not something to act on now.
    market_note = None
    if market_status != "open":
        market_note = (
            f"market is {market_status} - levels apply to the next session and the "
            "opening price may gap away from them"
        )

    return PublicationDecision(
        action=action, conviction=conviction,
        reason=f"conviction {conviction:.1f} with complete data and no veto",
        definition=ACTION_DEFINITIONS[action], market_note=market_note,
    )


def dossier_freshness_conflict(
    horizon: str, dossier_age_days: int | None, max_age_by_horizon: dict | None = None
) -> str | None:
    """R-7: a one-month view resting on a six-month-old dossier is a mismatch."""
    if dossier_age_days is None:
        return None
    limits = max_age_by_horizon or {"intraday": 7, "swing": 45, "positional": 120}
    limit = limits.get(horizon, 45)
    if dossier_age_days > limit:
        return (
            f"research is {dossier_age_days} days old against a {horizon} horizon "
            f"(limit {limit}) - the qualitative view may no longer hold"
        )
    return None


# ===========================================================================
# §9.4: portfolio limits and the kill switch
# ===========================================================================


@dataclass
class RiskLimit:
    name: str
    value: float
    limit: float
    breached: bool
    severity: str          # warn | breach
    message: str


@dataclass
class RiskAssessment:
    limits: list[RiskLimit] = field(default_factory=list)
    halt: bool = False
    halt_reason: str | None = None

    @property
    def breaches(self) -> list[RiskLimit]:
        return [limit for limit in self.limits if limit.breached]

    def to_dict(self) -> dict:
        return {
            "halt": self.halt, "halt_reason": self.halt_reason,
            "breaches": [
                {"name": b.name, "value": b.value, "limit": b.limit,
                 "severity": b.severity, "message": b.message}
                for b in self.breaches
            ],
            "checked": len(self.limits),
        }


def assess_portfolio_risk(
    drawdown_pct: float, daily_pnl_pct: float, var_95_pct: float,
    concentration: dict[str, float], position_weights: dict[str, float] | None = None,
) -> RiskAssessment:
    """Evaluate every portfolio limit and decide whether to stop entirely.

    A kill switch matters because the failure mode it guards against is
    behavioural: a system in drawdown keeps issuing confident recommendations,
    and each one looks reasonable on its own.
    """
    assessment = RiskAssessment()

    def check(name: str, value: float, limit: float, worse_is_lower: bool,
              message: str, severity: str = "breach") -> RiskLimit:
        breached = value < limit if worse_is_lower else value > limit
        entry = RiskLimit(name, round(value, 3), limit, breached,
                          severity if breached else "ok", message)
        assessment.limits.append(entry)
        return entry

    drawdown = check(
        "max_drawdown", drawdown_pct, MAX_PORTFOLIO_DRAWDOWN, True,
        f"drawdown {drawdown_pct:.1f}% breaches the {MAX_PORTFOLIO_DRAWDOWN}% limit",
    )
    daily = check(
        "daily_loss", daily_pnl_pct, MAX_DAILY_LOSS, True,
        f"today's loss {daily_pnl_pct:.1f}% breaches the {MAX_DAILY_LOSS}% limit",
    )
    check(
        "var_95", var_95_pct, MAX_VAR_95, False,
        f"1-day 95% VaR {var_95_pct:.1f}% exceeds the {MAX_VAR_95}% limit",
        severity="warn",
    )

    for sector, weight in (concentration or {}).items():
        check(
            f"sector:{sector}", weight, MAX_SECTOR_CONCENTRATION, False,
            f"{sector} is {weight:.0f}% of the book, above the "
            f"{MAX_SECTOR_CONCENTRATION:.0f}% limit",
            severity="warn",
        )

    for symbol, weight in (position_weights or {}).items():
        check(
            f"position:{symbol}", weight, MAX_SINGLE_POSITION, False,
            f"{symbol} is {weight:.0f}% of the book, above the "
            f"{MAX_SINGLE_POSITION:.0f}% limit",
            severity="warn",
        )

    # Only the two capital-preservation limits stop the system.
    if drawdown.breached:
        assessment.halt = True
        assessment.halt_reason = drawdown.message
    elif daily.breached:
        assessment.halt = True
        assessment.halt_reason = daily.message

    if assessment.halt:
        log.error("portfolio kill switch engaged: %s", assessment.halt_reason)

    return assessment


@dataclass
class KillSwitch:
    """Explicit, sticky, and manually cleared.

    Auto-resuming the moment a metric ticks back over the line would defeat the
    purpose: the point is to force a human to look.
    """

    engaged: bool = False
    reason: str | None = None
    engaged_at: datetime | None = None
    cleared_at: datetime | None = None
    history: list[dict] = field(default_factory=list)

    def engage(self, reason: str) -> bool:
        if self.engaged:
            return False
        self.engaged = True
        self.reason = reason
        self.engaged_at = datetime.now(timezone.utc)
        self.history.append({"at": self.engaged_at.isoformat(), "event": "engaged",
                             "reason": reason})
        return True

    def clear(self, acknowledged_by: str) -> bool:
        if not self.engaged:
            return False
        self.engaged = False
        self.cleared_at = datetime.now(timezone.utc)
        self.history.append({"at": self.cleared_at.isoformat(), "event": "cleared",
                             "by": acknowledged_by, "was": self.reason})
        self.reason = None
        return True

    def to_dict(self) -> dict:
        return {
            "engaged": self.engaged, "reason": self.reason,
            "engaged_at": self.engaged_at.isoformat() if self.engaged_at else None,
            "history": self.history[-5:],
        }


# ===========================================================================
# §9.4: methodology, stated rather than implied
# ===========================================================================


def parametric_var(returns: np.ndarray, confidence: float = 0.95) -> tuple[float, str]:
    """Normal-assumption VaR, returned with its own health warning.

    Equity returns are fat-tailed, so this understates the tail. It is reported
    alongside historical VaR precisely so the gap between them is visible.
    """
    if len(returns) < 20:
        return 0.0, "insufficient history"

    z = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263}.get(confidence, 1.6449)
    mean, sigma = float(np.mean(returns)), float(np.std(returns))
    var = abs(mean - z * sigma)

    excess_kurtosis = float(
        np.mean(((returns - mean) / sigma) ** 4) - 3
    ) if sigma > 1e-9 else 0.0
    caveat = (
        f"normal assumption; excess kurtosis {excess_kurtosis:.1f} means the true tail "
        "is heavier than this"
        if excess_kurtosis > 1
        else "normal assumption"
    )
    return round(var, 5), caveat


def correlation_fallback(
    observations: int, minimum: int = 60
) -> tuple[float | None, str | None]:
    """Short history cannot support a correlation estimate.

    Returning a confident number from 12 observations is worse than returning
    nothing, because it will be used for diversification.
    """
    if observations >= minimum:
        return None, None
    return 1.0, (
        f"only {observations} observations (need {minimum}) - assuming full correlation, "
        "which is the conservative choice for a diversification decision"
    )


def gap_risk_haircut(overnight_vol_pct: float, position_pct: float) -> tuple[float, str]:
    """Size down for the risk a stop cannot protect against.

    A stop does not work across a gap, so overnight exposure carries a risk the
    stop distance does not describe.
    """
    if overnight_vol_pct <= 2.0:
        return position_pct, "no haircut: overnight volatility is modest"

    haircut = min(0.5, (overnight_vol_pct - 2.0) / 20)
    adjusted = position_pct * (1 - haircut)
    return round(adjusted, 3), (
        f"reduced {haircut:.0%} for {overnight_vol_pct:.1f}% overnight volatility - "
        "a stop cannot protect across a gap"
    )

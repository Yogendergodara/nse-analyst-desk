"""Live position health scoring (spec 5.6, ALG-12).

Hot path: runs on every candle close and on any stop/target trigger, in
milliseconds, with no LLM. The verdict never waits on a model — the model only
writes the explanation afterwards.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from alphadesk.algo import signals
from alphadesk.domain.constants import round_trip_cost
from alphadesk.domain.types import (
    IndicatorSet,
    PersistenceView,
    Position,
    PositionHealth,
    Verdict,
)

WEIGHTS = {
    "technical_state": 0.30,
    "momentum": 0.20,
    "thesis_intact": 0.20,
    "news_sentiment": 0.15,
    "risk_headroom": 0.15,
}


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


# ===========================================================================
# Persistence: is this a dip or a decline?
# ===========================================================================
#
# The verdict above reads the *level* - price against its stop, health against
# a threshold. A level says nothing about whether the fall persists, so on its
# own it sells every temporary pullback and buys every dip that keeps falling.
#
# Three estimators already in `algo/signals.py` answer the missing question,
# and they answer different halves of it:
#
#   trend_character        does this name revert at all, or does it trend?
#   mean_reversion_half_life   if it reverts, how fast? 3 days and 90 days are
#                          opposite trades on the same reading.
#   downside_break         did the level genuinely shift down, and is it
#                          still down, or has the price come back?
#
# The gate only ever moves a verdict one step, and only on positive evidence.
# "Random walk" and "unknown" are not evidence, so they change nothing - the
# honest default is the ungated verdict, not a softer one.

#: Beyond this a reversion is real but too slow to hold a swing position
#: through. Ninety days of "it comes back eventually" is not a reason to keep
#: a losing position open.
MAX_ACTIONABLE_HALF_LIFE = 21.0

_SOFTEN = {Verdict.EXIT: Verdict.TRIM, Verdict.TRIM: Verdict.HOLD}
_ESCALATE = {Verdict.TRIM: Verdict.EXIT, Verdict.HOLD: Verdict.TRIM}


def read_persistence(closes: "pd.Series | None") -> PersistenceView | None:
    """Measure persistence from a close series, or return `None`.

    `None` means "not measured" and leaves the verdict exactly as the level
    logic set it. It is deliberately not a `PersistenceView` full of defaults -
    a missing history and a measured random walk are different findings and
    must not collapse into the same object.
    """
    if closes is None:
        return None
    series = pd.Series(closes).dropna().astype(float)
    if len(series) < 30:
        return None

    hurst = signals.hurst_exponent(series)
    character = signals.trend_character(hurst, len(series))
    half_life = signals.mean_reversion_half_life(series)
    # `downside_break`, not `cusum_break`: the latter references the pooled mean
    # and so reports an *upward* break at the start of a flat-then-falling
    # series. Right answer to a different question.
    break_info = signals.downside_break(series)

    # A break that has since healed is history, not a live problem. Counting
    # bars since detection was the first attempt and it asks the wrong
    # question - it measures when the fall started, not whether it is over.
    broke_down = bool(break_info.get("detected")) and not break_info.get("recovered")
    return PersistenceView(
        character=character,
        half_life=round(half_life, 1) if half_life is not None else None,
        broke_down=broke_down,
        bars_since_break=break_info.get("bars_since") if broke_down else None,
        recovered=bool(break_info.get("recovered")),
        drawdown_from_baseline=break_info.get("drawdown_from_baseline"),
    )


def _reverts_quickly(view: PersistenceView) -> bool:
    return (
        view.character == "mean_reverting"
        and view.half_life is not None
        and view.half_life <= MAX_ACTIONABLE_HALF_LIFE
    )


def apply_persistence(
    verdict: Verdict,
    reason: str,
    view: PersistenceView | None,
    stop_breached: bool,
) -> tuple[Verdict, str, PersistenceView | None]:
    """Confirm a sell, or hold through a dip.

    A breached stop is never softened. The user set that price themselves, and
    quietly overriding an instruction because a statistic disagrees is not a
    judgement this system gets to make.
    """
    if view is None:
        return verdict, reason, None

    if not stop_breached and verdict in _SOFTEN and _reverts_quickly(view):
        if view.broke_down:
            # It reverts *and* the level broke. The break is the stronger
            # evidence: reversion around an old mean is no comfort once the
            # mean itself has moved.
            view.adjustment = None
            view.note = (
                "mean-reverting, but the level broke down - reversion is to a "
                "lower mean"
            )
            return verdict, reason, view
        softened = _SOFTEN[verdict]
        view.adjustment = "softened"
        view.note = (
            f"{verdict.value} held back to {softened.value}: mean-reverting with "
            f"a {view.half_life:.0f}-day half-life and no break in the level"
        )
        return softened, f"{reason} - but the fall looks temporary", view

    if verdict in _ESCALATE and view.character == "trending" and view.broke_down:
        escalated = _ESCALATE[verdict]
        view.adjustment = "escalated"
        view.note = (
            f"{verdict.value} raised to {escalated.value}: the level broke down "
            "and the name trends rather than reverting"
        )
        return escalated, f"{reason} - and the decline is persistent", view

    return verdict, reason, view


def _add_is_supported(view: PersistenceView | None) -> tuple[bool, str | None]:
    """Buying more is adding risk, so it needs positive evidence, not silence.

    Without a measurement the historical behaviour stands. With one, a dip in
    a name that does not demonstrably revert is a coin flip, and 'coin flip'
    is not a reason to increase a position.
    """
    if view is None:
        return True, None
    if view.broke_down:
        return False, "price broke down - this is not a re-entry"
    if view.character == "mean_reverting":
        if view.half_life is not None and view.half_life <= MAX_ACTIONABLE_HALF_LIFE:
            return True, None
        return False, "reverts too slowly to treat the dip as a re-entry"
    if view.character == "trending":
        return True, None
    return False, f"no evidence the dip reverts ({view.character})"


def score(
    position: Position,
    ind: IndicatorSet,
    sentiment: float = 0.0,
    original_drivers: dict[str, float] | None = None,
    closes: "pd.Series | None" = None,
) -> PositionHealth:
    ltp = ind.close
    invested = position.qty * position.avg_price
    current = position.qty * ltp
    costs = round_trip_cost(invested, current)

    d: dict[str, float] = {}

    d["technical_state"] = _clamp(
        0.5
        + (0.0 if ind.ema200 is None else 0.25 * (1 if ltp > ind.ema200 else -1))
        + 0.15 * (1 if ltp > ind.ema50 else -1)
        + 0.10 * (1 if ind.ema20 > ind.ema50 else -1)
    )
    d["momentum"] = _clamp(
        0.5 + 0.3 * (1 if ind.macd_hist > 0 else -1) + 0.2 * max(-1, min(1, ind.rel_strength / 12))
    )

    # Is the reason we bought still true?
    if original_drivers:
        still_true = sum(
            1
            for k, v in original_drivers.items()
            if (v > 0 and d.get("technical_state", 0.5) > 0.45) or v <= 0
        )
        d["thesis_intact"] = _clamp(still_true / max(len(original_drivers), 1))
    else:
        # No recorded entry drivers: infer from price progress and current structure,
        # blended so a position merely underwater is not treated as a broken thesis.
        progress = _clamp(0.5 + (ltp / position.avg_price - 1) * 4)
        d["thesis_intact"] = _clamp(0.5 * progress + 0.5 * d["technical_state"])

    d["news_sentiment"] = _clamp(0.5 + sentiment / 2)

    if position.stop_loss and position.stop_loss < ltp:
        headroom = (ltp - position.stop_loss) / max(ind.atr14, ltp * 0.005)
        d["risk_headroom"] = _clamp(headroom / 3)
    else:
        d["risk_headroom"] = 0.15 if position.stop_loss else 0.5

    if ind.realised_vol > 60:
        d["risk_headroom"] *= 0.7

    health = sum(WEIGHTS[k] * v for k, v in d.items()) * 100

    stop_breached = bool(position.stop_loss and ltp <= position.stop_loss)
    target_hit = bool(position.target and ltp >= position.target)
    view = read_persistence(closes)

    if stop_breached:
        verdict, reason = Verdict.EXIT, f"stop-loss breached at {position.stop_loss:.2f}"
    elif d["thesis_intact"] < 0.30 and health < 55:
        # Both must agree — a broken thesis on an otherwise healthy position is a
        # signal to trim, not to dump.
        verdict, reason = Verdict.EXIT, "original thesis no longer intact"
    elif d["thesis_intact"] < 0.30:
        verdict, reason = Verdict.TRIM, "thesis weakening while price structure holds"
    elif health < 35:
        verdict, reason = Verdict.EXIT, f"health {health:.0f} below exit threshold"
    elif target_hit:
        verdict, reason = Verdict.TRIM, "target reached — book partial, trail the rest"
    elif health < 50:
        verdict, reason = Verdict.TRIM, f"health {health:.0f} deteriorating"
    elif health >= 70 and ltp <= ind.ema20 * 1.02:
        supported, blocker = _add_is_supported(view)
        if supported:
            verdict, reason = (
                Verdict.ADD,
                f"health {health:.0f} and price back at a re-entry zone",
            )
        else:
            # Healthy and cheap is only half an argument. Without evidence the
            # dip reverts, adding to the position is buying a falling knife
            # with extra steps.
            verdict, reason = Verdict.HOLD, f"health {health:.0f} - {blocker}"
    else:
        verdict, reason = Verdict.HOLD, f"health {health:.0f} - thesis intact"

    verdict, reason, view = apply_persistence(verdict, reason, view, stop_breached)

    days = max((datetime.now(timezone.utc) - position.opened_at).days, 0)

    return PositionHealth(
        position_id=position.id,
        user_id=position.user_id,
        symbol=position.symbol,
        ltp=round(ltp, 2),
        qty=position.qty,
        avg_price=position.avg_price,
        invested=round(invested, 2),
        current_value=round(current, 2),
        pnl_abs=round(current - invested, 2),
        pnl_pct=round((current / invested - 1) * 100, 2) if invested else 0.0,
        net_pnl_after_costs=round(current - invested - costs, 2),
        health_score=round(health, 1),
        verdict=verdict,
        reason=reason,
        drivers={k: round(v, 3) for k, v in d.items()},
        days_held=days,
        persistence=view,
    )

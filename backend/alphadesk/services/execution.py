"""Execution simulation (GAPS B-1 … B-9, §9.3 sizing).

The backtest already walked the path bar by bar and charged real costs. What it
still did was fill optimistically, and one of those assumptions flattered every
downside number in the system:

  **B-2 gap-through-stop.** A stock that gaps ₹100 → ₹80 through a ₹95 stop was
  booked at ₹95, a 5% loss. In reality the first available price is ₹80 and the
  loss is 20%. Overnight gaps are exactly when stops fail, so assuming they hold
  removes the losses that matter most.

Also here: entry slippage (B-1), partial fills and liquidity caps (B-3, B-4),
position limits (B-5), delisting and suspension during a hold (B-7), a versioned
cost schedule (B-8), and the sizing rules the naive formula omitted — lot size,
tick size, ADV participation and circuit bands (§9.3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from alphadesk.algo.risk import (  # noqa: F401  (re-exported for existing callers)
    MAX_ADV_PARTICIPATION,
    SizingConstraints,
    SizingResult,
    liquidity_capped_quantity,
    round_to_tick,
    size_position,
)

log = logging.getLogger(__name__)

COST_SCHEDULE_VERSION = "nse-delivery-2026-01"     # B-8

DEFAULT_SLIPPAGE_BPS = 5.0        # 0.05% on entry, on top of modelled impact
DEFAULT_TICK = 0.05               # NSE equity tick


class FillType:
    LIMIT = "limit"
    STOP = "stop"
    GAP_THROUGH_STOP = "gap_through_stop"
    TARGET = "target"
    CLOSE = "close"
    NO_FILL = "no_fill"
    HALTED = "halted"


@dataclass
class Fill:
    price: float
    quantity: int
    fill_type: str
    bar_index: int
    slippage_pct: float = 0.0
    note: str = ""

    @property
    def filled(self) -> bool:
        return self.quantity > 0


# ===========================================================================
# B-1 / B-2: exits
# ===========================================================================


def resolve_exit(
    bar: pd.Series, stop: float, target: float, bar_index: int,
    prev_close: float | None = None,
) -> Fill | None:
    """Decide the exit for one bar, honestly.

    Order of checks matters and is deliberately pessimistic:

      1. a gap that opens beyond the stop fills AT THE OPEN, not at the stop
      2. a bar spanning both levels is a stop, since intraday order is unknown
      3. only then the ordinary intrabar stop or target
    """
    open_, high, low = float(bar["open"]), float(bar["high"]), float(bar["low"])

    # B-2. This is the whole point of the module.
    if open_ <= stop:
        slippage = (stop - open_) / stop * 100
        return Fill(
            price=open_, quantity=0, fill_type=FillType.GAP_THROUGH_STOP,
            bar_index=bar_index, slippage_pct=round(slippage, 3),
            note=(
                f"gapped through the {stop:.2f} stop and opened at {open_:.2f} - "
                f"{slippage:.2f}% worse than the stop implies"
            ),
        )

    # A gap straight through the target is a windfall, and is capped at the open
    # for the same reason: the first tradeable price is the open, not the target.
    if open_ >= target:
        return Fill(price=open_, quantity=0, fill_type=FillType.TARGET,
                    bar_index=bar_index, note=f"gapped above target, filled at {open_:.2f}")

    touched_stop = low <= stop
    touched_target = high >= target

    if touched_stop and touched_target:
        return Fill(price=stop, quantity=0, fill_type=FillType.STOP, bar_index=bar_index,
                    note="bar spanned both levels - scored as a stop, order unknown")
    if touched_stop:
        return Fill(price=stop, quantity=0, fill_type=FillType.STOP, bar_index=bar_index)
    if touched_target:
        return Fill(price=target, quantity=0, fill_type=FillType.TARGET, bar_index=bar_index)
    return None


def entry_fill(
    bar: pd.Series, intended: float, quantity: int,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS, impact_cost_pct: float = 0.0,
) -> Fill:
    """B-1: you do not get the closing price you decided on.

    A decision made on today's close is acted on tomorrow, and the fill carries
    both spread and market impact.
    """
    slippage_pct = slippage_bps / 100 + impact_cost_pct
    price = intended * (1 + slippage_pct / 100)

    # A gap beyond the intended entry means the setup is no longer the one that
    # was analysed. Chasing it is how a backtest invents returns.
    open_ = float(bar["open"])
    if open_ > intended * 1.02:
        return Fill(price=open_, quantity=0, fill_type=FillType.NO_FILL, bar_index=0,
                    note=f"opened {(open_ / intended - 1) * 100:.1f}% above the entry - not chased")

    return Fill(price=round(price, 2), quantity=quantity, fill_type=FillType.LIMIT,
                bar_index=0, slippage_pct=round(slippage_pct, 4))


# ===========================================================================
# B-3 / B-4: partial fills and liquidity
#
# `liquidity_capped_quantity` (B-4) now lives in algo/risk.py, re-exported
# above - `size_position` needs it too, and algo/ is where pure sizing
# arithmetic belongs.
# ===========================================================================


def simulate_partial_fill(
    desired: int, bar_volume: float, participation: float = MAX_ADV_PARTICIPATION
) -> tuple[int, bool]:
    """B-3: a large order is worked over several bars, not filled instantly."""
    available = int(bar_volume * participation)
    filled = min(desired, max(available, 0))
    return filled, filled < desired



# ===========================================================================
# B-7: corporate events during a hold
# ===========================================================================


@dataclass
class HoldingEvent:
    kind: str                 # delisted | suspended | halted | merged
    on: date
    detail: str = ""


def check_holding_events(
    events: list[HoldingEvent], window: pd.DatetimeIndex
) -> HoldingEvent | None:
    """B-7: a position cannot be exited at a price that never traded.

    Marking a delisted holding at its last close is how a backtest books a
    recovery that never happened.
    """
    for event in sorted(events, key=lambda e: e.on):
        for ts in window:
            if ts.date() >= event.on:
                return event
    return None


# ===========================================================================
# B-8 / B-9: reproducibility
# ===========================================================================


@dataclass
class RunManifest:
    """Everything needed to reproduce a run exactly (B-9)."""

    seed: int
    cost_schedule: str = COST_SCHEDULE_VERSION
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    participation: float = MAX_ADV_PARTICIPATION
    hold_sessions: int = 10
    universe_size: int = 0
    config: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        import hashlib
        import json

        payload = json.dumps({
            "seed": self.seed, "costs": self.cost_schedule,
            "slippage": self.slippage_bps, "participation": self.participation,
            "hold": self.hold_sessions, "universe": self.universe_size,
            "config": self.config,
        }, sort_keys=True)
        return hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed, "cost_schedule": self.cost_schedule,
            "slippage_bps": self.slippage_bps, "participation": self.participation,
            "hold_sessions": self.hold_sessions, "universe_size": self.universe_size,
            "fingerprint": self.fingerprint(),
        }


def realism_report(fills: list[Fill]) -> dict:
    """How much of the result depends on assumptions the market need not honour."""
    if not fills:
        return {"fills": 0}

    gapped = [f for f in fills if f.fill_type == FillType.GAP_THROUGH_STOP]
    total_slippage = sum(f.slippage_pct for f in fills)

    return {
        "fills": len(fills),
        "gapped_through_stop": len(gapped),
        "gap_rate_pct": round(len(gapped) / len(fills) * 100, 1),
        "worst_gap_slippage_pct": round(max((f.slippage_pct for f in gapped), default=0.0), 2),
        "mean_slippage_pct": round(total_slippage / len(fills), 4),
        "no_fills": sum(1 for f in fills if f.fill_type == FillType.NO_FILL),
        "note": (
            "gap-through-stop fills are the difference between a modelled loss and a "
            "real one - a high rate here means the stop is decorative"
        ),
    }

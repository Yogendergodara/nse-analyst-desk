"""NSE session rules and the India transaction-cost schedule (spec STAT-1).

Rates are indicative and configurable — they change by regulation. What matters
architecturally is that no return is ever reported without passing through here.
"""

from __future__ import annotations

import hashlib

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

PRE_OPEN_START = time(9, 0)
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
CLOSING_SESSION_END = time(16, 0)

# NSE publishes each year's holiday list late in the previous year, so only years
# listed here are KNOWN. For any other year the calendar does not guess: `market_status`
# says "unknown", `calendar_status` says so, and the publication gate refuses. To extend:
# add the year from NSE's published circular - never estimate it.
NSE_HOLIDAYS_2026: set[date] = {
    date(2026, 1, 26),
    date(2026, 3, 4),
    date(2026, 3, 21),
    date(2026, 4, 1),
    date(2026, 4, 14),
    date(2026, 5, 1),
    date(2026, 8, 15),
    date(2026, 10, 2),
    date(2026, 11, 9),
    date(2026, 12, 25),
}


NSE_HOLIDAYS_BY_YEAR: dict[int, set[date]] = {2026: NSE_HOLIDAYS_2026}
CALENDAR_WARN_DAYS = 60


def calendar_covers(d: date) -> bool:
    """True when we hold the exchange's holiday list for `d`'s year."""
    return d.year in NSE_HOLIDAYS_BY_YEAR


def calendar_status(now: datetime | None = None) -> dict:
    """What the trading calendar knows, for the status endpoint and the cycle."""
    today = (now or datetime.now(IST)).astimezone(IST).date()
    years = sorted(NSE_HOLIDAYS_BY_YEAR)
    covered = calendar_covers(today)
    days_left = None
    warning = None
    if not covered:
        warning = (
            f"no holiday data for {today.year}: sessions are guessed as weekdays, so the "
            "market state and data-staleness checks cannot be trusted. Add the year from "
            "NSE's published holiday circular to NSE_HOLIDAYS_BY_YEAR."
        )
    elif years and today.year == max(years):
        days_left = (date(today.year + 1, 1, 1) - today).days
        if days_left <= CALENDAR_WARN_DAYS:
            warning = (
                f"holiday data ends with {today.year}: {days_left} days until "
                f"{today.year + 1} is uncovered. NSE publishes the next list late in the year."
            )
    return {"covered_years": years, "today_covered": covered,
            "days_until_uncovered": days_left, "warning": warning}


def ensure_aware(dt: datetime | None, default_tz=IST) -> datetime | None:
    """Attach a timezone to a naive datetime (GAPS D-21).

    Vendors and callers hand over naive timestamps routinely. Comparing one
    against a tz-aware index raises TypeError deep inside pandas, so every
    boundary that accepts a timestamp normalises here rather than crashing.
    """
    if dt is None:
        return None
    return dt.replace(tzinfo=default_tz) if dt.tzinfo is None else dt


def is_trading_day(d: date) -> bool:
    """Weekday and not a listed holiday. Outside the covered years there is no list, so
    this is only "is a weekday" - callers that matter check `calendar_covers` too."""
    return d.weekday() < 5 and d not in NSE_HOLIDAYS_BY_YEAR.get(d.year, set())


def last_completed_session(now: datetime | None = None) -> date:
    """The most recent trading day whose daily bar is final.

    Today only counts once the session has closed. Uses the holiday list above, which
    only covers 2026: a holiday we do not know about is counted as a session.
    """
    now = (now or datetime.now(IST)).astimezone(IST)
    day = now.date()
    if is_trading_day(day) and now.time() > MARKET_CLOSE:
        return day
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def trading_days_between(earlier: date, later: date) -> int:
    """Trading days in the half-open interval (earlier, later]."""
    count, day = 0, earlier
    while day < later:
        day += timedelta(days=1)
        if is_trading_day(day):
            count += 1
    return count


def market_status(now: datetime | None = None) -> str:
    now = (now or datetime.now(IST)).astimezone(IST)
    if not calendar_covers(now.date()):
        return "unknown"            # never claim "open" on a date whose holidays we do not hold
    if not is_trading_day(now.date()):
        return "holiday"
    t = now.time()
    if PRE_OPEN_START <= t < MARKET_OPEN:
        return "pre_open"
    if MARKET_OPEN <= t <= MARKET_CLOSE:
        return "open"
    return "closed"


# --------------------------------------------------------------- transaction costs

class CostSchedule:
    """Delivery (CNC) equity costs on NSE. Percentages are fractions, not %."""

    BROKERAGE_PCT = 0.0000          # discount brokers: zero on delivery
    BROKERAGE_CAP = 20.0
    STT_BUY = 0.001                 # 0.1% on buy value
    STT_SELL = 0.001                # 0.1% on sell value
    EXCHANGE_TXN = 0.0000297        # NSE
    SEBI_FEE = 0.000001             # Rs 10 per crore
    STAMP_DUTY_BUY = 0.00015        # 0.015% buy side only
    GST = 0.18                      # on brokerage + txn charges
    DP_CHARGE_PER_SELL = 15.0       # flat, per scrip per sell day


def buy_cost(value: float) -> float:
    c = CostSchedule
    brokerage = min(value * c.BROKERAGE_PCT, c.BROKERAGE_CAP)
    txn = value * c.EXCHANGE_TXN
    return (
        brokerage
        + value * c.STT_BUY
        + txn
        + value * c.SEBI_FEE
        + value * c.STAMP_DUTY_BUY
        + (brokerage + txn) * c.GST
    )


def sell_cost(value: float) -> float:
    c = CostSchedule
    brokerage = min(value * c.BROKERAGE_PCT, c.BROKERAGE_CAP)
    txn = value * c.EXCHANGE_TXN
    return (
        brokerage
        + value * c.STT_SELL
        + txn
        + value * c.SEBI_FEE
        + (brokerage + txn) * c.GST
        + c.DP_CHARGE_PER_SELL
    )


def round_trip_cost(buy_value: float, sell_value: float, impact_cost_pct: float = 0.0) -> float:
    """Total cost of a full round trip, including modelled slippage."""
    slippage = (buy_value + sell_value) * (impact_cost_pct / 100.0)
    return buy_cost(buy_value) + sell_cost(sell_value) + slippage


def breakeven_move_pct(price: float, qty: int, impact_cost_pct: float = 0.05) -> float:
    """How far price must move just to cover costs. Sanity check on every target."""
    value = price * max(qty, 1)
    cost = round_trip_cost(value, value, impact_cost_pct)
    return (cost / value) * 100.0


def stable_hash(text: str) -> int:
    """A hash that is the same in every process.

    Python randomises `hash()` for str per interpreter run (PEP 456, on by
    default since 3.3). Anything seeded from it - synthetic price series,
    generated ISINs, sampling decisions - silently changes on every restart,
    which turns a "deterministic" fixture into a different dataset each time and
    makes a failing test impossible to reproduce.
    """
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest())

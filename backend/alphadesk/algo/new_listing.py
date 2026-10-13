"""preset.startup: recently listed companies (QUERY_ROUTING §5.3, H13).

A newly listed company has little history, often no earnings and a P/E that means nothing, so the
default sleeves (P/E, ROCE, a 200-day trend) do not describe it. This profile ranks on growth, margin
trend, cash runway, momentum since listing and dilution instead.

Everything here is arithmetic on figures the feeds carry, and `None` wherever a figure is missing:

* `gross_margin_trend` - change in gross margin between the latest and the previous annual statement
  (two points, not a slope: the feeds give two annual periods, not quarters).
* `dilution`           - percent change in shares outstanding between the same two statements.
* `return_over_history` - first to last close of the bars in hand (at most 400 sessions, so for a
  company listed longer ago than that it is the return over the last 400 sessions, not since
  listing; the response says which).
* `cash_runway_quarters` - DECLARED and never measured: no configured feed carries a cash balance.
  It is dropped by the coverage rule with its reason. A guess would be a made-up number.

The sleeve weights are declared priors, not fitted.
"""

from __future__ import annotations

from datetime import date
from typing import Mapping

import pandas as pd

from alphadesk.algo import profiles as P

STARTUP = P.Profile(
    "preset.startup",
    {"growth": 0.35, "margin": 0.20, "runway": 0.20, "momentum": 0.15, "dilution": 0.10},
    source="declared prior, QUERY_ROUTING §5.3: a young company is judged on growth, margin "
           "direction, cash runway, momentum and dilution; P/E and ROCE are not used because losses "
           "are normal. Not fitted to any data",
    sleeve_spec={
        "growth": {"rev_growth_yoy": 1.0},
        "margin": {"gross_margin_trend": 1.0},
        "runway": {"cash_runway_quarters": 1.0},
        "momentum": {"return_over_history": 1.0},
        "dilution": {"dilution": 1.0},
    })
P.PRESET_PROFILES[STARTUP.id] = STARTUP

P.FEATURES.update({f.id: f for f in (
    P.Feature("gross_margin_trend", True),
    P.Feature("cash_runway_quarters", True, "no cash balance in any configured feed"),
    P.Feature("return_over_history", True),
    P.Feature("dilution", False),
)})


def _num(value: object) -> float | None:
    return P._num(value)


def _margin(statement: Mapping | None) -> float | None:
    if not statement:
        return None
    revenue, gross = _num(statement.get("revenue")), _num(statement.get("gross_profit"))
    if revenue is None or gross is None or revenue <= 0:
        return None
    return 100.0 * gross / revenue


def gross_margin_trend(current: Mapping | None, previous: Mapping | None) -> float | None:
    """Percentage-point change in gross margin, latest statement minus the previous one."""
    now, before = _margin(current), _margin(previous)
    return None if now is None or before is None else now - before


def dilution(current: Mapping | None, previous: Mapping | None) -> float | None:
    """Percent change in shares outstanding between the two statements (negative = buy-back)."""
    if not current or not previous:
        return None
    now, before = _num(current.get("shares_outstanding")), _num(previous.get("shares_outstanding"))
    if now is None or before is None or before <= 0:
        return None
    return 100.0 * (now / before - 1.0)


def return_over_history(closes: pd.Series | None) -> float | None:
    """Percent return from the first to the last close in hand."""
    if closes is None or len(closes) < 2:
        return None
    first, last = _num(closes.iloc[0]), _num(closes.iloc[-1])
    if first is None or last is None or first <= 0:
        return None
    return 100.0 * (last / first - 1.0)


def cash_runway_quarters(_statement: Mapping | None) -> float | None:
    """Cash divided by quarterly operating burn - not measurable without a cash balance."""
    return None


def listed_within(listed_on: date | None, today: date, years: int) -> bool | None:
    """True/False whether `listed_on` is within `years` calendar years of `today`; None if unknown."""
    if listed_on is None:
        return None
    try:
        cutoff = today.replace(year=today.year - years)
    except ValueError:                      # 29 February
        cutoff = today.replace(year=today.year - years, day=28)
    return listed_on >= cutoff


# Owner's decision, 2026-10-05 (NEXT_FIXES P-10): a startup is a company that was at most this many
# years old when it listed. A declared constant, not fitted to anything.
MAX_COMPANY_AGE_AT_LISTING = 20


def young_at_listing(founded_year: int | None, listed_on: date | None,
                     max_age: int = MAX_COMPANY_AGE_AT_LISTING) -> bool | None:
    """True when the company was at most `max_age` years old in the year it listed (inclusive: 20
    years passes, 21 does not). None when either fact is unknown - "could not check", never a pass.
    A founding year after the listing year is a data error and is unknown too."""
    if founded_year is None or listed_on is None or founded_year > listed_on.year:
        return None
    return listed_on.year - founded_year <= max_age


def startup_features(current: Mapping | None, previous: Mapping | None,
                     closes: pd.Series | None) -> dict[str, float | None]:
    return {
        "gross_margin_trend": gross_margin_trend(current, previous),
        "dilution": dilution(current, previous),
        "return_over_history": return_over_history(closes),
        "cash_runway_quarters": cash_runway_quarters(current),
    }

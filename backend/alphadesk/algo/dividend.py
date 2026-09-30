"""preset.dividend: companies that pay a dividend every year (QUERY_ROUTING §5.3, H10).

Three data rules, measured on real Yahoo data (TRACKER H10), shape every function here:

1. **The series is the only source** (`adapter.dividends`, from Yahoo's `Ticker.dividends`).
   Yahoo's summary fields are wrong for NSE names (`trailingAnnualDividendRate` is 0.0 for ITC,
   ONGC, POWERGRID ...), so nothing here reads them.
2. **Empty is not zero.** A record is `None` (unknown) when the feed could not answer, or when it
   answered with nothing for a symbol that has no prices either - a renamed ticker looks exactly
   like that. Only an empty record for a symbol WITH prices is a confirmed "pays nothing", and that
   confirmed nothing is a real 0.
3. **Amounts are per share as the feed lists them.** They were not cross-checked against a second
   source; existence and timing of payments were.

Financial years are Indian: FY2025-26 runs 1 April 2025 to 31 March 2026 and is numbered by the
year it ends (2026). A payment belongs to the year of its ex-date. A year is completed once its
31 March has passed.

Features, each `None` when it cannot be measured, never 0:

* `trailing_yield`       - dividends with an ex-date in the 365 days to `as_of`, / last price, %.
* `dividend_consistency` - financial years with a dividend, out of the last 5 completed.
* `dps_growth_3y`        - compound annual growth of dividends per share, the last completed year
                           against the one three years before it, %. `None` when that earlier year
                           paid nothing: growth from nothing has no rate.
* `payout_ratio`         - trailing-12-month DPS / EPS, %; EPS = net income / shares outstanding
                           from the latest annual statement. `None` when EPS <= 0 (a dividend paid
                           on a loss is flagged instead, see `row_flags`).
* `cfo_coverage`         - OPERATING cash flow / dividends paid, where dividends paid = trailing DPS
                           x shares outstanding. It is not free cash flow:
* `fcf_coverage`         - is declared and never measured. No configured feed extracts capital
                           expenditure, so FCF cannot be computed; the coverage rule drops it with
                           that reason and `cfo_coverage` carries the cover sleeve.

The profile's weights are declared priors (§5.3), not fitted to any data.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Iterable, Mapping

from alphadesk.algo import profiles as P
from alphadesk.algo.presets import EligibilityVerdict

Payment = tuple[date, float]
Record = tuple[Payment, ...]

# The rule id a concept names in `Concept.eligibility` (primary or secondary preset).
ELIGIBILITY_RULE = "dividend.paid_each_of_last_3_fy"
# Paid in EACH of the last 3 completed financial years (§5.3): one missed year in three is a company
# that has already cut once.
ELIGIBLE_YEARS = 3
CONSISTENCY_YEARS = 5
GROWTH_YEARS = 3
TRAILING_DAYS = 365
# Above 100% of earnings the dividend is paid from something other than this year's profit.
PAYOUT_FLAG_PCT = 100.0
# "Yield in the top 2% of the set" (§5.3). A top-2% statement is cross-sectional, and below
# RANK_MIN_N names there is no cross-section to speak of, so the flag is not raised there.
YIELD_TRAP_SHARE = 0.02
YIELD_TRAP_MIN_SET = P.RANK_MIN_N

UNAVAILABLE = "dividend history unavailable"
NOT_PAID = "no dividend in each of the last 3 financial years"


DIVIDEND = P.Profile(
    "preset.dividend",
    {"yield": 0.35, "cover": 0.25, "consistency": 0.20, "dps_growth": 0.10, "quality": 0.10},
    source="declared prior, QUERY_ROUTING §5.3: an income investor is served first by the yield, "
           "then by whether cash covers it, how reliably it is paid, whether it grows, and the "
           "quality of the business. Cover is operating cash flow, not free cash flow (no feed has "
           "capital expenditure). Not fitted to any data",
    sleeve_spec={
        "yield": {"trailing_yield": 1.0},
        "cover": {"fcf_coverage": 0.5, "cfo_coverage": 0.5},
        "consistency": {"dividend_consistency": 1.0},
        "dps_growth": {"dps_growth_3y": 1.0},
        "quality": dict(P.DEFAULT_SLEEVES["quality"]),
    })
P.PRESET_PROFILES[DIVIDEND.id] = DIVIDEND

P.FEATURES.update({f.id: f for f in (
    P.Feature("trailing_yield", True),
    P.Feature("cfo_coverage", True),
    P.Feature("fcf_coverage", True, "needs capital expenditure, which no configured feed extracts; "
                                    "cover is scored on operating cash flow instead"),
    P.Feature("dividend_consistency", True),
    P.Feature("dps_growth_3y", True),
    P.Feature("payout_ratio", False),
)})


# ------------------------------------------------------------------ financial years


def financial_year(day: date) -> int:
    """The Indian financial year a date falls in, numbered by the year it ends (31 March)."""
    return day.year + 1 if day.month >= 4 else day.year


def fy_label(fy: int) -> str:
    return f"FY{fy - 1}-{fy % 100:02d}"


def last_completed_fy(as_of: date) -> int:
    """The latest financial year whose 31 March is before `as_of` (31 March itself is still open)."""
    return financial_year(as_of) - 1


# ------------------------------------------------------------------ the record


def record(payments: Iterable | None, *, has_prices: bool) -> Record | None:
    """A normalised dividend record: `((ex_date, amount), ...)` oldest first, or `None` if unknown.

    `None` when the feed could not answer, when every entry it gave was unreadable, or when it gave
    nothing for a symbol that has no prices either. `()` - a confirmed "pays nothing" - only for a
    symbol that does have prices.
    """
    if payments is None:
        return None
    items = list(payments)
    clean: list[Payment] = []
    for item in items:
        try:
            day, amount = item
        except (TypeError, ValueError):
            continue
        value = P._num(amount)
        if isinstance(day, datetime):
            day = day.date()
        if value is None or value <= 0 or not isinstance(day, date):
            continue
        clean.append((day, value))
    if items and not clean:
        return None
    if not clean and not has_prices:
        return None
    return tuple(sorted(clean))


def per_financial_year(rec: Record, as_of: date) -> dict[int, float]:
    """Dividends per share by financial year, counting only ex-dates up to `as_of`."""
    totals: dict[int, float] = {}
    for day, amount in rec:
        if day <= as_of:
            totals[financial_year(day)] = totals.get(financial_year(day), 0.0) + amount
    return totals


def trailing_dps(rec: Record | None, as_of: date) -> float | None:
    """Dividends per share with an ex-date in the 365 days ending on `as_of` (inclusive)."""
    if rec is None:
        return None
    start = as_of - timedelta(days=TRAILING_DAYS)
    return float(sum(amount for day, amount in rec if start < day <= as_of))


# ------------------------------------------------------------------ features


def trailing_yield(rec: Record | None, as_of: date, price: object) -> float | None:
    dps, p = trailing_dps(rec, as_of), P._num(price)
    if dps is None or p is None or p <= 0:
        return None
    return 100.0 * dps / p


def dividend_consistency(rec: Record | None, as_of: date,
                         years: int = CONSISTENCY_YEARS) -> float | None:
    """How many of the last `years` completed financial years had a dividend."""
    if rec is None:
        return None
    totals, last = per_financial_year(rec, as_of), last_completed_fy(as_of)
    return float(sum(1 for fy in range(last - years + 1, last + 1) if totals.get(fy, 0.0) > 0))


def dps_growth(rec: Record | None, as_of: date, years: int = GROWTH_YEARS) -> float | None:
    """Compound annual growth of DPS, last completed year vs `years` before it, in percent."""
    if rec is None:
        return None
    totals, last = per_financial_year(rec, as_of), last_completed_fy(as_of)
    start, end = totals.get(last - years, 0.0), totals.get(last, 0.0)
    if start <= 0:
        return None
    return 100.0 * ((end / start) ** (1.0 / years) - 1.0)


def eps(statement: Mapping | None) -> float | None:
    st = statement or {}
    income, shares = P._num(st.get("net_income")), P._num(st.get("shares_outstanding"))
    if income is None or shares is None or shares <= 0:
        return None
    return income / shares


def payout_ratio(rec: Record | None, as_of: date, statement: Mapping | None) -> float | None:
    dps, e = trailing_dps(rec, as_of), eps(statement)
    if dps is None or e is None or e <= 0:
        return None
    return 100.0 * dps / e


def pays_on_a_loss(rec: Record | None, as_of: date, statement: Mapping | None) -> bool:
    """A dividend paid in the last 12 months by a company whose latest EPS is zero or negative."""
    dps, e = trailing_dps(rec, as_of), eps(statement)
    return dps is not None and dps > 0 and e is not None and e <= 0


def cfo_coverage(rec: Record | None, as_of: date, statement: Mapping | None) -> float | None:
    """Operating cash flow / dividends paid (trailing DPS x shares). NOT free cash flow."""
    st = statement or {}
    dps = trailing_dps(rec, as_of)
    cfo, shares = P._num(st.get("cash_flow_ops")), P._num(st.get("shares_outstanding"))
    if dps is None or dps <= 0 or cfo is None or shares is None or shares <= 0:
        return None
    return cfo / (dps * shares)


def fcf_coverage(_rec: Record | None, _as_of: date, _statement: Mapping | None) -> float | None:
    """Free cash flow / dividends paid - not measurable: no feed extracts capital expenditure."""
    return None


def dividend_features(rec: Record | None, as_of: date, price: object,
                      statement: Mapping | None) -> dict[str, float | None]:
    return {
        "trailing_yield": trailing_yield(rec, as_of, price),
        "dividend_consistency": dividend_consistency(rec, as_of),
        "dps_growth_3y": dps_growth(rec, as_of),
        "payout_ratio": payout_ratio(rec, as_of, statement),
        "cfo_coverage": cfo_coverage(rec, as_of, statement),
        "fcf_coverage": fcf_coverage(rec, as_of, statement),
    }


# ------------------------------------------------------------------ eligibility and flags


def dividend_check(rec: Record | None, as_of: date, years: int = ELIGIBLE_YEARS) -> EligibilityVerdict:
    """Paid a dividend in each of the last `years` completed financial years.

    Unknown history is `insufficient` ("dividend history unavailable") - never read as "pays
    nothing", and never a pass.
    """
    if rec is None:
        return EligibilityVerdict("insufficient", [UNAVAILABLE])
    totals, last = per_financial_year(rec, as_of), last_completed_fy(as_of)
    missing = [fy for fy in range(last - years + 1, last + 1) if totals.get(fy, 0.0) <= 0]
    if missing:
        return EligibilityVerdict("fail", [f"{NOT_PAID}: none in "
                                           + ", ".join(fy_label(fy) for fy in missing)])
    return EligibilityVerdict("pass")


def category(verdict: EligibilityVerdict) -> str | None:
    """The reason group a verdict is counted under in the trace."""
    return {"insufficient": UNAVAILABLE, "fail": NOT_PAID}.get(verdict.status)


def row_flags(features: Mapping[str, Mapping[str, float | None]],
              loss_payers: Iterable[str] = ()) -> dict[str, list[str]]:
    """Warnings on eligible rows: payout above 100% of earnings, and a yield in the set's top 2%.

    The flags annotate; they never remove a name or change its score.
    """
    losses = set(loss_payers)
    flags: dict[str, list[str]] = {s: [] for s in features}
    for symbol, f in features.items():
        ratio = f.get("payout_ratio")
        if ratio is not None and ratio > PAYOUT_FLAG_PCT:
            flags[symbol].append(f"paying more than it earns: dividends are {ratio:.0f}% of "
                                 "earnings per share")
        elif symbol in losses:
            flags[symbol].append("paying more than it earns: a dividend paid on a loss")
    yields = {s: float(f["trailing_yield"]) for s, f in features.items()
              if P._finite(f.get("trailing_yield"))}
    if len(yields) >= YIELD_TRAP_MIN_SET:
        top = max(1, math.ceil(YIELD_TRAP_SHARE * len(yields)))
        cutoff = sorted(yields.values(), reverse=True)[top - 1]
        for symbol, value in yields.items():
            if value >= cutoff and value > 0:
                flags[symbol].append(f"yield trap? a trailing yield of {value:.1f}% is in the top "
                                     f"2% of this set")
    return {s: v for s, v in flags.items() if v}

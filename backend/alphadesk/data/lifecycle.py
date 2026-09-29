"""Symbol lifecycle (GAPS D-10 … D-15).

Three tables already existed with no logic behind them. Each omission has a
specific, quiet failure mode:

  D-10  point-in-time index membership. Backtesting today's Nifty 500 over
        2020 only ever tests companies that survived to 2026. Survivorship bias
        does not announce itself — it just makes every historical result better
        than it should be.

  D-11  ISIN continuity. NSE tickers change (renames, mergers). Keying history
        on the ticker string silently splits one company's history in two, and
        the 200-EMA quietly restarts.

  D-12  delisting and suspension. A suspended scrip keeps its last traded price
        forever; without a status check the portfolio shows a frozen number as
        live P&L and the health score keeps scoring a stock that cannot be sold.

  D-13  mergers, demergers, relisting, series transitions (EQ / BE / SM).
  D-14  intraday band changes, trading halts, exchange outages.
  D-15  auction and pre-open semantics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum

from alphadesk.domain.constants import ensure_aware

log = logging.getLogger(__name__)


class ListingStatus(StrEnum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELISTED = "delisted"
    MERGED = "merged"


class Series(StrEnum):
    EQ = "EQ"        # normal rolling settlement
    BE = "BE"        # trade-for-trade: no intraday netting, surveillance-adjacent
    BZ = "BZ"        # trade-for-trade, non-compliant
    SM = "SM"        # SME platform
    ST = "ST"        # SME trade-for-trade


TRADEABLE_SERIES = {Series.EQ}


@dataclass
class SymbolRecord:
    symbol: str
    isin: str
    name: str
    status: ListingStatus = ListingStatus.ACTIVE
    series: Series = Series.EQ
    listed_on: date | None = None
    delisted_on: date | None = None
    suspended_from: date | None = None
    successor_symbol: str | None = None      # renames, mergers
    last_traded_price: float | None = None
    last_trade_date: date | None = None

    @property
    def tradeable(self) -> tuple[bool, str | None]:
        if self.status is ListingStatus.DELISTED:
            return False, f"delisted on {self.delisted_on}"
        if self.status is ListingStatus.MERGED:
            return False, f"merged into {self.successor_symbol}"
        if self.status is ListingStatus.SUSPENDED:
            return False, f"suspended from {self.suspended_from}"
        if self.series not in TRADEABLE_SERIES:
            return False, f"series {self.series} is not normal rolling settlement"
        return True, None

    def price_is_stale(self, now: date | None = None, max_age_days: int = 3) -> bool:
        """D-12: a frozen last price must never be displayed as live P&L."""
        if self.last_trade_date is None:
            return True
        return ((now or date.today()) - self.last_trade_date).days > max_age_days


# ===========================================================================
# D-11: ISIN continuity
# ===========================================================================


@dataclass
class SymbolResolver:
    """Resolves a ticker to a stable identity and stitches renamed history.

    ISIN is the anchor. A ticker is only a label, and NSE reuses and reassigns
    them.
    """

    records: dict[str, SymbolRecord] = field(default_factory=dict)

    def add(self, record: SymbolRecord) -> None:
        self.records[record.symbol.upper()] = record

    def by_isin(self, isin: str) -> list[SymbolRecord]:
        return [r for r in self.records.values() if r.isin == isin]

    def canonical(self, symbol: str) -> SymbolRecord | None:
        """Follow the successor chain to the currently listed ticker."""
        record = self.records.get(symbol.upper())
        seen: set[str] = set()
        while record and record.successor_symbol:
            if record.successor_symbol in seen:
                log.error("successor cycle detected at %s", record.symbol)
                break
            seen.add(record.symbol)
            nxt = self.records.get(record.successor_symbol.upper())
            if nxt is None:
                break
            record = nxt
        return record

    def history_chain(self, symbol: str) -> list[str]:
        """Every ticker this company has traded under, oldest first.

        Without this, a rename splits the price series and every long-window
        indicator silently restarts.
        """
        record = self.records.get(symbol.upper())
        if record is None:
            return [symbol.upper()]

        chain = [r.symbol for r in self.by_isin(record.isin)]
        chain.sort(key=lambda s: self.records[s].listed_on or date.min)
        return chain or [record.symbol]


# ===========================================================================
# D-10: point-in-time index membership
# ===========================================================================


@dataclass(frozen=True)
class MembershipSpan:
    symbol: str
    index_name: str
    from_date: date
    to_date: date | None = None       # None = still a member

    def covers(self, when: date) -> bool:
        if when < self.from_date:
            return False
        return self.to_date is None or when <= self.to_date


class IndexMembership:
    """The universe *as it was*, not as it is (NFR-404).

    Backtesting today's index over history is survivorship bias by
    construction: every constituent is a company that survived and qualified.
    """

    def __init__(self, spans: list[MembershipSpan] | None = None) -> None:
        self.spans = list(spans or [])

    def add(self, span: MembershipSpan) -> None:
        self.spans.append(span)

    def members_on(self, index_name: str, when: date | datetime) -> list[str]:
        day = when.date() if isinstance(when, datetime) else when
        return sorted(
            {s.symbol for s in self.spans if s.index_name == index_name and s.covers(day)}
        )

    def was_member(self, symbol: str, index_name: str, when: date | datetime) -> bool:
        return symbol.upper() in self.members_on(index_name, when)

    def survivorship_delta(
        self, index_name: str, historical: date, today: date | None = None
    ) -> dict:
        """How much bias would using today's list introduce?"""
        today = today or date.today()
        then = set(self.members_on(index_name, historical))
        now = set(self.members_on(index_name, today))
        dropped = then - now
        return {
            "index": index_name,
            "as_of": str(historical),
            "members_then": len(then),
            "members_now": len(now),
            "dropped_since": sorted(dropped),
            "survivorship_bias_pct": round(len(dropped) / max(len(then), 1) * 100, 1),
        }


# ===========================================================================
# D-12 / D-14: tradability at a point in time
# ===========================================================================


@dataclass
class TradingHalt:
    symbol: str | None            # None = market-wide
    from_ts: datetime
    to_ts: datetime | None
    reason: str

    def active_at(self, when: datetime) -> bool:
        """Halt windows and the clock they are compared against reach this from
        different places - a config file, a vendor feed, `datetime.now()` - and
        mixing naive with aware raises rather than returning a wrong answer.
        Normalising here is what stops a configured halt from crashing the cycle
        at exactly the moment it is needed (D-21)."""
        when = ensure_aware(when)
        start = ensure_aware(self.from_ts)
        if when < start:
            return False
        return self.to_ts is None or when <= ensure_aware(self.to_ts)


class TradabilityService:
    """One question, answered honestly: could this have been traded, then?"""

    def __init__(self, resolver: SymbolResolver,
                 halts: list[TradingHalt] | None = None) -> None:
        self.resolver = resolver
        self.halts = list(halts or [])

    def check(self, symbol: str, when: datetime | None = None) -> tuple[bool, str | None]:
        when = ensure_aware(when or datetime.now())
        record = self.resolver.records.get(symbol.upper())
        if record is None:
            return False, "unknown symbol"

        ok, reason = record.tradeable
        if not ok:
            return False, reason

        for halt in self.halts:
            if halt.symbol in (None, symbol.upper()) and halt.active_at(when):
                scope = "market-wide" if halt.symbol is None else "scrip"
                return False, f"{scope} halt: {halt.reason}"

        if record.price_is_stale(when.date()):
            return False, (
                f"no trade since {record.last_trade_date} - the last price is stale, "
                "not live"
            )
        return True, None

    def freeze_untradeable(self, positions: list) -> list[dict]:
        """D-12: mark positions whose price can no longer be trusted.

        A delisted holding must show as frozen, not as a live valuation that
        happens never to change.
        """
        frozen = []
        for position in positions:
            ok, reason = self.check(position.symbol)
            if not ok:
                frozen.append({
                    "position_id": position.id, "symbol": position.symbol,
                    "reason": reason, "action": "freeze valuation",
                })
        return frozen


# ===========================================================================
# D-13: mergers and demergers
# ===========================================================================


@dataclass
class MergerEvent:
    """`ratio` shares of the successor per 1 share of the predecessor."""

    predecessor: str
    successor: str
    effective_date: date
    ratio: float
    kind: str = "merger"        # merger | demerger


def apply_merger(position, event: MergerEvent) -> dict:
    """Convert a holding into the successor at the exchange ratio."""
    new_qty = position.qty * event.ratio
    new_avg = (position.qty * position.avg_price) / new_qty if new_qty else 0.0
    return {
        "symbol": event.successor,
        "qty": new_qty,
        "avg_price": round(new_avg, 4),
        "note": (
            f"{event.kind} of {event.predecessor} into {event.successor} "
            f"at {event.ratio} on {event.effective_date}"
        ),
    }


# ===========================================================================
# D-15: session semantics
# ===========================================================================


def session_phase(now: datetime) -> str:
    """Pre-open prices are indicative, not executable — callers must know."""
    from alphadesk.domain.constants import market_status

    return market_status(now)


def price_is_executable(now: datetime) -> tuple[bool, str]:
    phase = session_phase(now)
    if phase == "open":
        return True, "continuous session"
    if phase == "pre_open":
        return False, "pre-open: indicative equilibrium price, not executable"
    if phase == "holiday":
        return False, "exchange holiday"
    if phase == "unknown":
        return False, "trading calendar has no holiday data for this year: session state unknown"
    return False, "market closed: last traded price, not live"


def is_muhurat(when: date) -> bool:
    """A one-hour ceremonial evening session. Volumes are unrepresentative and
    should not feed liquidity or volatility statistics."""
    return when in _MUHURAT_SESSIONS


_MUHURAT_SESSIONS: set[date] = {
    date(2026, 11, 8),
}


def filter_session_bars(df, exclude_muhurat: bool = True):
    """Drop bars that would distort statistics (D-15)."""
    if df.empty or not exclude_muhurat:
        return df
    keep = [ts for ts in df.index if not is_muhurat(ts.date())]
    return df.loc[keep]

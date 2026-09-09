"""Feed hygiene (GAPS D-16 … D-25).

A live feed is not a clean stream. It repeats itself, arrives out of order,
prints zeroes during an outage, times quotes in the vendor's clock rather than
the exchange's, and occasionally drops a whole session. Every one of those is
silent: the number still looks like a number, and it flows straight into an
indicator.

This module is the gate between a vendor and the platform. Nothing reaches the
store without passing through it, and everything it rejects is counted.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from alphadesk.domain.constants import IST, ensure_aware, is_trading_day
from alphadesk.domain.types import Quote

log = logging.getLogger(__name__)

MAX_CLOCK_SKEW_S = 30.0
MAX_TICK_MOVE_PCT = 25.0      # beyond a circuit band: a print, not a price


class RejectReason:
    DUPLICATE = "duplicate"
    OUT_OF_ORDER = "out_of_order"
    STALE_SEQUENCE = "stale_sequence"
    NON_POSITIVE_PRICE = "non_positive_price"
    IMPLAUSIBLE_MOVE = "implausible_move"
    CLOCK_SKEW = "clock_skew"
    FUTURE_TIMESTAMP = "future_timestamp"
    NEGATIVE_VOLUME = "negative_volume"
    CROSSED_BOOK = "crossed_book"


@dataclass
class QualityStats:
    accepted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    @property
    def total(self) -> int:
        return self.accepted + sum(self.rejected.values())

    @property
    def reject_rate(self) -> float:
        return sum(self.rejected.values()) / self.total if self.total else 0.0

    def snapshot(self) -> dict:
        return {
            "accepted": self.accepted,
            "rejected": dict(self.rejected),
            "reject_rate": round(self.reject_rate, 4),
        }


@dataclass
class TickGate:
    """Per-symbol validation of a live quote stream (D-16 … D-21).

    Deliberately stateful: duplicate and ordering checks are only possible with
    memory of what came before.
    """

    max_move_pct: float = MAX_TICK_MOVE_PCT
    max_skew_s: float = MAX_CLOCK_SKEW_S
    stats: QualityStats = field(default_factory=QualityStats)

    _last_ts: dict[str, datetime] = field(default_factory=dict)
    _last_price: dict[str, float] = field(default_factory=dict)
    _last_seq: dict[str, int] = field(default_factory=dict)
    _seen: dict[str, deque] = field(default_factory=dict)

    def accept(
        self, quote: Quote, sequence: int | None = None, now: datetime | None = None
    ) -> tuple[bool, str | None]:
        symbol = quote.symbol
        now = ensure_aware(now) or datetime.now(IST)
        ts = ensure_aware(quote.ts)

        # D-19/D-21: a vendor clock ahead of ours means we cannot trust ordering
        if ts > now + timedelta(seconds=self.max_skew_s):
            return self._reject(RejectReason.FUTURE_TIMESTAMP)
        if (now - ts).total_seconds() > 3600:
            return self._reject(RejectReason.CLOCK_SKEW)

        # D-20: a zero or negative print is an outage artefact, never a price
        if quote.ltp is None or quote.ltp <= 0 or not np.isfinite(quote.ltp):
            return self._reject(RejectReason.NON_POSITIVE_PRICE)
        if quote.volume is not None and quote.volume < 0:
            return self._reject(RejectReason.NEGATIVE_VOLUME)

        # D-18: sequence numbers, where the vendor supplies them
        if sequence is not None:
            last_seq = self._last_seq.get(symbol)
            if last_seq is not None and sequence <= last_seq:
                return self._reject(RejectReason.STALE_SEQUENCE)

        # D-16: exact repeats
        seen = self._seen.setdefault(symbol, deque(maxlen=64))
        fingerprint = (ts, round(quote.ltp, 4), quote.volume)
        if fingerprint in seen:
            return self._reject(RejectReason.DUPLICATE)

        # D-17: a tick older than one already processed
        last_ts = self._last_ts.get(symbol)
        if last_ts is not None and ts < last_ts:
            return self._reject(RejectReason.OUT_OF_ORDER)

        # D-20: a move no circuit band permits is a bad print
        last_price = self._last_price.get(symbol)
        if last_price:
            move = abs(quote.ltp / last_price - 1) * 100
            if move > self.max_move_pct:
                return self._reject(RejectReason.IMPLAUSIBLE_MOVE)

        seen.append(fingerprint)
        self._last_ts[symbol] = ts
        self._last_price[symbol] = quote.ltp
        if sequence is not None:
            self._last_seq[symbol] = sequence
        self.stats.accepted += 1
        return True, None

    def filter(self, quotes: list[Quote], now: datetime | None = None) -> list[Quote]:
        return [q for q in quotes if self.accept(q, now=now)[0]]

    def _reject(self, reason: str) -> tuple[bool, str]:
        self.stats.reject(reason)
        return False, reason


# ===========================================================================
# D-23: candle completeness
# ===========================================================================


@dataclass
class CandleAudit:
    symbol: str
    expected: int
    present: int
    missing_days: list[str] = field(default_factory=list)
    invalid_bars: list[dict] = field(default_factory=list)
    duplicated: int = 0

    @property
    def completeness(self) -> float:
        return round(self.present / self.expected, 4) if self.expected else 0.0

    @property
    def usable(self) -> bool:
        """Below 95% complete, indicators computed on this series are not trustworthy."""
        return self.completeness >= 0.95 and not self.invalid_bars


def audit_candles(symbol: str, df: pd.DataFrame, start: datetime, end: datetime) -> CandleAudit:
    """Compare a stored series against the trading calendar (D-23)."""
    expected_days = []
    day = start.date()
    while day <= end.date():
        if is_trading_day(day):
            expected_days.append(day)
        day += timedelta(days=1)

    present_days = {ts.date() for ts in df.index} if not df.empty else set()
    missing = [str(d) for d in expected_days if d not in present_days]

    invalid: list[dict] = []
    if not df.empty:
        for ts, row in df.iterrows():
            problems = []
            if row["close"] <= 0 or row["open"] <= 0:
                problems.append("non-positive price")
            if row["high"] < row["low"]:
                problems.append("high below low")
            if not (row["low"] <= row["close"] <= row["high"]):
                problems.append("close outside range")
            if not (row["low"] <= row["open"] <= row["high"]):
                problems.append("open outside range")
            if row.get("volume", 0) < 0:
                problems.append("negative volume")
            if problems:
                invalid.append({"ts": str(ts), "problems": problems})

    duplicated = int(df.index.duplicated().sum()) if not df.empty else 0

    return CandleAudit(
        symbol=symbol, expected=len(expected_days), present=len(present_days),
        missing_days=missing[:20], invalid_bars=invalid[:20], duplicated=duplicated,
    )


# ===========================================================================
# D-22: data quality score
# ===========================================================================


def quality_score(audit: CandleAudit, tick_stats: QualityStats | None = None) -> dict:
    """A single number the screener can veto on.

    Trading a symbol whose data is 80% complete is trading a fiction.
    """
    score = 100.0
    score -= (1 - audit.completeness) * 60
    score -= min(len(audit.invalid_bars) * 5, 25)
    score -= min(audit.duplicated * 2, 10)
    if tick_stats and tick_stats.total:
        score -= min(tick_stats.reject_rate * 100, 20)

    score = max(0.0, round(score, 1))
    return {
        "symbol": audit.symbol,
        "score": score,
        "grade": "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "F",
        "tradeable": score >= 75,
        "completeness": audit.completeness,
        "invalid_bars": len(audit.invalid_bars),
        "missing_days": len(audit.missing_days),
    }


# ===========================================================================
# D-24: bhavcopy reconciliation (FR-107)
# ===========================================================================


@dataclass
class ReconciliationResult:
    symbol: str
    matched: bool
    field_deltas: dict[str, float] = field(default_factory=dict)
    corrected: bool = False

    @property
    def material(self) -> bool:
        return any(abs(v) > 0.001 for v in self.field_deltas.values())


def reconcile_with_bhavcopy(
    intraday: pd.DataFrame, bhavcopy: dict[str, dict], tolerance: float = 0.001
) -> list[ReconciliationResult]:
    """EOD truth wins over the intraday stream.

    Intraday aggregation drifts: a dropped tick moves the high, a late print
    moves the close. The published bhavcopy is the exchange's own record, so
    where they disagree the bhavcopy is right.
    """
    results = []
    for symbol, official in bhavcopy.items():
        if symbol not in intraday.index:
            results.append(ReconciliationResult(symbol, matched=False,
                                                field_deltas={"missing": 1.0}))
            continue

        row = intraday.loc[symbol]
        deltas = {}
        for column in ("open", "high", "low", "close"):
            if column in official and column in row:
                ours, theirs = float(row[column]), float(official[column])
                if theirs:
                    deltas[column] = round((ours - theirs) / theirs, 6)

        matched = all(abs(v) <= tolerance for v in deltas.values())
        results.append(ReconciliationResult(symbol, matched=matched, field_deltas=deltas))

    return results


def apply_bhavcopy_corrections(
    df: pd.DataFrame, bhavcopy: dict[str, dict], trade_date: datetime
) -> tuple[pd.DataFrame, int]:
    """Overwrite the day's bar with the exchange's published values."""
    if df.empty:
        return df, 0

    out = df.copy()
    day = ensure_aware(trade_date)
    corrected = 0

    for ts in out.index:
        if ts.date() != day.date():
            continue
        for symbol, official in bhavcopy.items():
            for column in ("open", "high", "low", "close", "volume"):
                if column in official:
                    out.loc[ts, column] = official[column]
            corrected += 1
    return out, corrected


# ===========================================================================
# D-25: fundamental restatements
# ===========================================================================


def detect_restatement(
    previous: dict, current: dict, threshold: float = 0.02
) -> list[dict]:
    """A restated prior period invalidates anything derived from the old figure.

    Companies revise published numbers. Silently overwriting them means a
    backtest is scored against figures that did not exist at decision time.
    """
    changes = []
    for key, old in previous.items():
        if key not in current or not isinstance(old, (int, float)):
            continue
        new = current[key]
        if not isinstance(new, (int, float)) or old == 0:
            continue
        delta = (new - old) / abs(old)
        if abs(delta) > threshold:
            changes.append({
                "field": key, "previous": old, "current": new,
                "change_pct": round(delta * 100, 2),
                "material": abs(delta) > 0.10,
            })
    return changes

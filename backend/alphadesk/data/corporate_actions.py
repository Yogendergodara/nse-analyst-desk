"""Corporate-action adjustment of the price series (GAPS D-7, D-8, D-9).

Position adjustment was already handled. This is the other half, and the more
consequential one: **an unadjusted candle series is the single biggest source of
false technical signals in Indian equity data.**

A 1:5 split prints as an 80% single-day crash. Every indicator computed across
that bar is wrong — the 200-EMA, ATR, every pivot, every pattern — and the
screener will read a healthy company as a collapsing one for months afterwards.

Rules implemented here:

  D-7  back-adjust OHLC before the ex-date by the cumulative factor; volume is
       adjusted inversely so turnover is preserved
  D-8  vendor priority when sources disagree: exchange filing beats registrar
       beats data vendor
  D-9  the ex-date is the boundary, not the record or announcement date, and
       the adjustment applies to bars strictly BEFORE it
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from alphadesk.domain.types import CorporateAction

log = logging.getLogger(__name__)

# D-8: lower number wins when two sources describe the same action.
SOURCE_PRIORITY = {
    "exchange_filing": 1,
    "registrar": 2,
    "data_vendor": 3,
    "manual": 4,
}


@dataclass(slots=True)
class AdjustmentAudit:
    symbol: str
    applied: list[dict]
    bars_adjusted: int
    cumulative_factor: float

    @property
    def changed(self) -> bool:
        return self.bars_adjusted > 0


def _ex_date(action: CorporateAction) -> date:
    ex = action.ex_date
    return ex.date() if isinstance(ex, datetime) else ex


def dedupe_actions(actions: list[CorporateAction],
                   sources: dict[str, str] | None = None) -> list[CorporateAction]:
    """D-8: one action per (symbol, ex-date, type); best source wins.

    Vendors routinely double-report the same split with slightly different
    ratios. Applying both would double-adjust the entire history.
    """
    sources = sources or {}
    best: dict[tuple[str, date, str], CorporateAction] = {}

    for action in actions:
        key = (action.symbol, _ex_date(action), action.action_type)
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = action
            continue

        new_rank = SOURCE_PRIORITY.get(sources.get(action.id, "data_vendor"), 99)
        old_rank = SOURCE_PRIORITY.get(sources.get(incumbent.id, "data_vendor"), 99)
        if new_rank < old_rank:
            log.info(
                "corporate action %s on %s: preferring %s over %s",
                action.action_type, action.symbol,
                sources.get(action.id), sources.get(incumbent.id),
            )
            best[key] = action

    return sorted(best.values(), key=lambda a: _ex_date(a))


def adjust_series(
    df: pd.DataFrame,
    actions: list[CorporateAction],
    sources: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, AdjustmentAudit]:
    """Back-adjust OHLCV for every action, most recent first.

    Bars strictly before an ex-date are multiplied by the price factor; volume
    is divided by it so `close * volume` (turnover) is unchanged. Bars on or
    after the ex-date already trade at the new price and are left alone.
    """
    if df.empty or not actions:
        return df.copy(), AdjustmentAudit(
            symbol=actions[0].symbol if actions else "", applied=[], bars_adjusted=0,
            cumulative_factor=1.0,
        )

    out = df.copy()
    applied: list[dict] = []
    cumulative = 1.0
    touched = 0

    # Apply newest first so each factor sees the already-adjusted earlier history.
    for action in sorted(dedupe_actions(actions, sources), key=_ex_date, reverse=True):
        factor = action.adjustment_factor
        if factor <= 0 or abs(factor - 1.0) < 1e-9:
            continue

        ex = pd.Timestamp(_ex_date(action))
        if out.index.tz is not None:
            ex = ex.tz_localize(out.index.tz)

        mask = out.index < ex          # D-9: strictly before the ex-date
        count = int(mask.sum())
        if count == 0:
            continue

        for column in ("open", "high", "low", "close"):
            if column in out:
                out.loc[mask, column] = out.loc[mask, column] * factor
        if "volume" in out:
            out.loc[mask, "volume"] = (out.loc[mask, "volume"] / factor).round()

        cumulative *= factor
        touched = max(touched, count)
        applied.append({
            "id": action.id, "type": action.action_type, "ex_date": str(_ex_date(action)),
            "factor": round(factor, 6), "bars": count,
        })
        log.info(
            "adjusted %s: %s on %s, factor %.4f across %d bars",
            action.symbol, action.action_type, _ex_date(action), factor, count,
        )

    return out, AdjustmentAudit(
        symbol=actions[0].symbol, applied=applied, bars_adjusted=touched,
        cumulative_factor=round(cumulative, 6),
    )


def adjusted_history(
    adapter, symbol: str, bars: int, as_of: date | None = None,
) -> tuple[pd.DataFrame, AdjustmentAudit | None]:
    """Fetch history and back-adjust it for corporate actions in one step.

    Any caller that reads `adapter.history()` directly instead of going
    through this gets the D-7 bug back: a 5:1 split priced the 200-day
    average at Rs 12,947 against a Rs 3,122 close, RSI 23.5. `services/cycle.py`
    always did this; `services/backtest.py` did not (GAPS B-6) - a strategy
    could be back-tested against a distorted series and validated in the live
    cycle against a correct one, with no test catching the mismatch because
    each path had its own separately-mocked adapter.
    """
    df = adapter.history(symbol, bars, as_of=as_of) if as_of is not None else adapter.history(symbol, bars)
    if df.empty or not hasattr(adapter, "corporate_actions"):
        return df, None

    actions = adapter.corporate_actions(symbol)
    if not actions:
        return df, None

    adjusted, audit = adjust_series(df, actions)
    if audit.changed:
        log.info(
            "%s: adjusted %d bars for %d corporate actions (factor %.4f)",
            symbol, audit.bars_adjusted, len(audit.applied), audit.cumulative_factor,
        )
    return adjusted, audit


def detect_unadjusted_action(df: pd.DataFrame, threshold: float = 0.35) -> list[dict]:
    """Flag single-day moves large enough to be an unadjusted corporate action.

    A safety net, not a substitute for the CA feed: if a bar drops ~50% or ~80%
    overnight with no matching action on file, the far likelier explanation is a
    missed bonus or split than a real collapse.
    """
    if len(df) < 5:
        return []

    returns = df["close"].pct_change()
    suspects = []

    # ratios a genuine CA produces: 1:1 bonus, 3:2, 1:2, 1:5, 1:10 splits
    known = {0.5: "1:1 bonus / 2:1 split", 0.6667: "3:2", 0.3333: "3:1 split",
             0.2: "5:1 split", 0.1: "10:1 split"}

    for ts, change in returns.items():
        if pd.isna(change) or change > -threshold:
            continue
        ratio = 1 + change
        match = next(
            (label for value, label in known.items() if abs(ratio - value) < 0.03), None
        )
        suspects.append({
            "ts": str(ts), "change_pct": round(change * 100, 2),
            "implied_ratio": round(ratio, 4),
            "likely_action": match or "unknown",
            "confidence": "high" if match else "low",
        })

    return suspects


class CorporateActionService:
    """Applies actions to stored candles and records what it did."""

    def __init__(self, store) -> None:
        self.store = store

    async def adjust_symbol(
        self, symbol: str, actions: list[CorporateAction], tf: str = "1d", days: int = 2000
    ) -> AdjustmentAudit:
        df = await self.store.get_candles(symbol, tf, days)
        if df.empty:
            return AdjustmentAudit(symbol, [], 0, 1.0)

        adjusted, audit = adjust_series(df, actions)
        if audit.changed:
            await self.store.upsert_candles(symbol, tf, adjusted)
        return audit

    async def audit_universe(self, symbols: list[str], tf: str = "1d") -> list[dict]:
        """Scan for price breaks that look like unadjusted actions."""
        findings = []
        for symbol in symbols:
            df = await self.store.get_candles(symbol, tf, 400)
            for suspect in detect_unadjusted_action(df):
                findings.append({"symbol": symbol, **suspect})
        return findings

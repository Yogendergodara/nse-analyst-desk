"""Stage 1: deterministic rule screen, 500 -> ~50 (spec FR-201, ALG-1).

Vectorised, sub-2s over the full universe, and the place where NSE surveillance
vetoes are applied before anything expensive happens downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

from alphadesk.domain.types import IndicatorSet, Regime, ScripStatus


@dataclass(slots=True)
class ScreenCandidate:
    symbol: str
    score: float
    reasons: list[str]


MIN_TURNOVER = 5_00_00_000.0   # Rs 5 crore 20d average
MAX_IMPACT_COST = 0.50         # percent
MIN_PRICE = 20.0


def _floor(symbol: str, reason: str, rejected: dict[str, str],
           notes: dict[str, list[str]] | None, data_rules_only: bool) -> bool:
    """Apply one floor. True = keep the name (recorded as a note); False = rejected."""
    if data_rules_only:
        if notes is not None:
            notes.setdefault(symbol, []).append(reason)
        return True
    rejected[symbol] = reason
    return False


def screen(
    indicators: dict[str, IndicatorSet],
    statuses: dict[str, ScripStatus],
    regime: Regime,
    limit: int = 50,
    data_rules_only: bool = False,
    notes: dict[str, list[str]] | None = None,
) -> tuple[list[ScreenCandidate], dict[str, str]]:
    """Return (candidates, rejections). Rejections are kept — never silent.

    `data_rules_only=True` is for a caller that has already chosen WHICH names it wants
    ranked (a filtered query). Then only a surveillance block removes a name (history and
    tradability are decided upstream). The liquidity, price and volatility floors and the
    momentum score are ranking and sizing matters, not reasons a stock the user asked for
    cannot be ranked: they are recorded in `notes[symbol]` so the row can say so, and the
    name stays.
    """
    candidates: list[ScreenCandidate] = []
    rejected: dict[str, str] = {}

    for symbol, ind in indicators.items():
        status = statuses.get(symbol)

        if status is not None:
            blocked, why = status.blocked
            if blocked:
                rejected[symbol] = why or "surveillance"
                continue
            if status.avg_turnover_20d < MIN_TURNOVER:
                if not _floor(symbol, "below liquidity floor", rejected, notes, data_rules_only):
                    continue
            if status.impact_cost > MAX_IMPACT_COST:
                if not _floor(symbol, f"impact cost {status.impact_cost:.2f}% too high",
                              rejected, notes, data_rules_only):
                    continue

        if ind.close < MIN_PRICE:
            if not _floor(symbol, "price below floor", rejected, notes, data_rules_only):
                continue
        if ind.realised_vol < 12:
            if not _floor(symbol, "insufficient volatility to pay for costs",
                          rejected, notes, data_rules_only):
                continue
        if ind.realised_vol > 90:
            if not _floor(symbol, "volatility too extreme to size safely",
                          rejected, notes, data_rules_only):
                continue

        score, reasons = 0.0, []

        if ind.ema200 is not None and ind.close > ind.ema200:
            score += 20
            reasons.append("above 200-EMA")
        if ind.ema200 is not None and ind.ema20 > ind.ema50 > ind.ema200:
            score += 15
            reasons.append("EMA stack aligned")
        if ind.adx14 > 22:
            score += 12
            reasons.append(f"ADX {ind.adx14:.0f} — trending")
        if 45 <= ind.rsi14 <= 68:
            score += 10
            reasons.append("RSI in constructive band")
        elif ind.rsi14 > 78:
            score -= 12
            reasons.append("RSI overbought")
        if ind.macd_hist > 0:
            score += 8
            reasons.append("MACD histogram positive")
        if ind.volume_ratio_20d > 1.5:
            score += 12
            reasons.append(f"volume {ind.volume_ratio_20d:.1f}x average")
        if ind.rel_strength > 0:
            score += 13
            reasons.append("outperforming the index")
        if ind.dist_from_52w_high is not None and ind.dist_from_52w_high > -8:
            score += 10
            reasons.append("near 52-week high")

        # In risk-off, demand stronger trend confirmation before spending an LLM call.
        if regime is Regime.RISK_OFF:
            score -= 10
            if not data_rules_only and ind.ema200 is not None and ind.close < ind.ema200:
                rejected[symbol] = "below 200-EMA in a risk-off regime"
                continue

        if not data_rules_only and score <= 25:
            rejected[symbol] = f"screen score {score:.0f} below threshold"
            continue

        candidates.append(ScreenCandidate(symbol=symbol, score=score, reasons=reasons))

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:limit], rejected

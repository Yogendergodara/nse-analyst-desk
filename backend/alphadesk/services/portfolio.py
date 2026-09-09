"""Portfolio tracking: live P&L, health verdicts, risk panel, paper book.

Backed by the Store abstraction (P0), so identical code runs against Postgres or
in memory. Corporate actions are applied to open positions here (DI-3) — without
that, a bonus issue halves the price and fires a false stop-loss alert on every
holding.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from alphadesk.adapters.universe import sector_of
from alphadesk.algo import health as health_mod
from alphadesk.algo import risk as riskmod
from alphadesk.compute import indicators as ind_mod
from alphadesk.config import settings
from alphadesk.data.store import Store
from alphadesk.domain.types import (
    CorporateAction,
    PortfolioRisk,
    Position,
    PositionHealth,
    Recommendation,
)

log = logging.getLogger(__name__)


class PortfolioService:
    """Store-backed portfolio operations."""

    def __init__(self, store: Store) -> None:
        self.store = store

    # ------------------------------------------------------------------ crud

    async def add(
        self,
        symbol: str,
        qty: float,
        avg_price: float,
        stop_loss: float | None = None,
        target: float | None = None,
        paper: bool = False,
        opened_at: datetime | None = None,
        user_id: str | None = None,
    ) -> Position:
        pos = Position(
            id=str(uuid.uuid4()),
            user_id=user_id,
            symbol=symbol.upper(),
            qty=qty,
            avg_price=avg_price,
            opened_at=opened_at or datetime.now(timezone.utc),
            stop_loss=stop_loss,
            target=target,
            paper=paper,
        )
        await self.store.add_position(pos)
        return pos

    async def remove(self, position_id: str, user_id: str | None = None) -> bool:
        return await self.store.remove_position(position_id, user_id)

    async def all(
        self, include_paper: bool = True, user_id: str | None = None
    ) -> list[Position]:
        """Every position, or one user's.

        `user_id=None` means "the whole book" and is for desk-wide jobs -
        corporate actions, the nightly scorer. Anything reached from a request
        must pass the caller's id, or one user sees another's holdings.
        """
        return await self.store.get_positions(include_paper, user_id)

    async def get(self, position_id: str, user_id: str | None = None) -> Position | None:
        return await self.store.get_position(position_id, user_id)

    async def track_picks(self, picks: list[Recommendation]) -> int:
        """Paper-track every published pick (FR-508) — an honest live track record."""
        existing = {p.symbol for p in await self.all() if p.paper}
        added = 0
        for pick in picks:
            if pick.symbol in existing or pick.suggested_qty <= 0:
                continue
            await self.add(
                symbol=pick.symbol,
                qty=pick.suggested_qty,
                avg_price=pick.entry_high,
                stop_loss=pick.stop_loss,
                target=pick.target1,
                paper=True,
            )
            added += 1
        return added

    # ------------------------------------------------------------ corporate actions

    async def apply_corporate_actions(
        self, actions: list[CorporateAction], user_id: str | None = None
    ) -> list[dict]:
        """DI-3: adjust qty, average price, stop and target on the ex-date.

        `adjustment_factor` is the price multiplier: a 1:1 bonus is 0.5 (price
        halves, quantity doubles). Idempotency is the caller's job via
        `Position.last_ca_applied`.

        `user_id=None` adjusts the whole desk, which is what the nightly job
        wants. A request must pass its caller's id: otherwise one user filing a
        split rewrites every other user's holdings in that symbol.
        """
        applied: list[dict] = []
        for action in actions:
            factor = action.adjustment_factor
            if factor <= 0 or abs(factor - 1.0) < 1e-9:
                continue
            for pos in await self.all(user_id=user_id):
                if pos.symbol != action.symbol or pos.last_ca_applied == action.id:
                    continue
                new_qty = pos.qty / factor
                new_avg = pos.avg_price * factor
                fields: dict = {
                    "qty": new_qty,
                    "avg_price": new_avg,
                    "last_ca_applied": action.id,
                }
                if pos.stop_loss:
                    fields["stop_loss"] = pos.stop_loss * factor
                if pos.target:
                    fields["target"] = pos.target * factor
                await self.store.update_position(pos.id, **fields)
                applied.append(
                    {
                        "position_id": pos.id,
                        "symbol": pos.symbol,
                        "action": action.action_type,
                        "factor": factor,
                        "qty": f"{pos.qty:g} -> {new_qty:g}",
                        "avg_price": f"{pos.avg_price:.2f} -> {new_avg:.2f}",
                    }
                )
        return applied

    # ------------------------------------------------------------------ scoring

    async def health(
        self, adapter, positions: list[Position] | None = None,
        user_id: str | None = None,
    ) -> list[PositionHealth]:
        if positions is None:
            positions = await self.all(user_id=user_id)

        # Every position used to be priced sequentially, each a blocking
        # adapter call on the event loop thread - a book of 20 holdings
        # against the real (yfinance) adapter serialised 20+ network round
        # trips on *every* portfolio page load, freezing the whole process
        # for every other user meanwhile. Concurrent and off-thread instead.
        async def _one(pos: Position) -> PositionHealth | None:
            try:
                df = await asyncio.to_thread(adapter.history, pos.symbol, 260)
                if len(df) < 210:
                    return None
                enriched = ind_mod.compute_all(df)
                ind = ind_mod.latest_indicator_set(pos.symbol, enriched)
                # live price during the session, fetched alongside news rather
                # than after it
                live_price, news = await asyncio.gather(
                    asyncio.to_thread(adapter.last_price, pos.symbol),
                    asyncio.to_thread(adapter.news, pos.symbol),
                )
                ind.close = live_price
                # A real news feed carries headlines, not scores. Items
                # without a sentiment are skipped rather than counted as
                # neutral - averaging in a zero for every unscored article
                # drags the mean toward nothing and calls it a measurement.
                scored = [
                    n["sentiment"] * n["materiality"] / 5
                    for n in news
                    if n.get("sentiment") is not None
                    and n.get("materiality") is not None
                ]
                sentiment = float(np.mean(scored)) if scored else 0.0
                # The close series is what lets the scorer tell a dip from
                # a decline; without it the verdict falls back to level-only.
                return health_mod.score(pos, ind, sentiment, closes=df["close"])
            except Exception as exc:
                # One unpriceable holding must not hide every other position.
                # A delisted scrip, a renamed ticker or a typo that predates
                # validation would otherwise 500 the whole portfolio page and
                # leave no way to even see the bad row, let alone delete it.
                log.warning(
                    "skipping %s in portfolio health: %s", pos.symbol, exc
                )
                return None

        results = await asyncio.gather(*[_one(pos) for pos in positions])
        out = [h for h in results if h is not None]

        out.sort(key=lambda h: h.health_score)
        if out:
            await self.store.save_position_health(out)
        return out

    async def risk(self, adapter, healths: list[PositionHealth]) -> PortfolioRisk:
        if not healths:
            return PortfolioRisk(
                total_invested=0, current_value=0, pnl_abs=0, pnl_pct=0, var_95=0, cvar_95=0,
                beta=0, max_drawdown=0, concentration={}, top_correlations=[], warnings=[],
            )

        invested = sum(h.invested for h in healths)
        current = sum(h.current_value for h in healths)
        weights = {h.symbol: h.current_value / current for h in healths} if current else {}

        # One blocking adapter call per holding, previously sequential on the
        # event loop thread - fetched concurrently and off-thread instead.
        histories = await asyncio.gather(
            *[asyncio.to_thread(adapter.history, h.symbol, 130) for h in healths]
        )
        returns: dict[str, pd.Series] = {
            h.symbol: df["close"].pct_change().dropna().tail(120).reset_index(drop=True)
            for h, df in zip(healths, histories)
        }

        panel = pd.DataFrame(returns).dropna()
        warnings: list[str] = []

        if len(panel) > 20:
            port_returns = (panel * pd.Series(weights)).sum(axis=1).to_numpy()
            var, cvar = riskmod.historical_var(port_returns)
            equity = np.cumprod(1 + port_returns)
            mdd = riskmod.max_drawdown(equity)
            index_hist = await asyncio.to_thread(adapter.index_history, 130)
            index_ret = index_hist["close"].pct_change().dropna().tail(len(panel))
            beta = (
                float(
                    np.cov(port_returns, index_ret.to_numpy()[: len(port_returns)])[0][1]
                    / max(np.var(index_ret.to_numpy()[: len(port_returns)]), 1e-9)
                )
                if len(index_ret) >= len(port_returns)
                else None
            )
        else:
            # Not "measured and found riskless" - not measured. `0.0`/beta=1.0
            # here would show a thin-history book as the safest possible
            # portfolio, which is backwards: this is exactly the book a real
            # number could not be computed for.
            var = cvar = mdd = beta = None
            warnings.append(
                f"only {len(panel)} days of overlapping price history across "
                "the book (need 20+) - VaR, CVaR, beta and max drawdown cannot "
                "be computed"
            )

        corr = riskmod.correlation_matrix(returns)
        pairs = []
        if not corr.empty:
            cols = list(corr.columns)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    c = float(corr.iloc[i, j])
                    if abs(c) > 0.7:
                        pairs.append({"a": cols[i], "b": cols[j], "correlation": round(c, 2)})
            pairs.sort(key=lambda p: -abs(p["correlation"]))

        concentration: dict[str, float] = {}
        for h in healths:
            sec = sector_of(h.symbol)
            concentration[sec] = round(
                concentration.get(sec, 0.0) + weights.get(h.symbol, 0.0) * 100, 1
            )

        for sec, pct in concentration.items():
            if pct > 40:
                warnings.append(f"{sec} is {pct:.0f}% of the book - concentrated")
        for h in healths:
            if weights.get(h.symbol, 0) > 0.25:
                warnings.append(f"{h.symbol} is {weights[h.symbol] * 100:.0f}% of the book")
        if pairs and abs(pairs[0]["correlation"]) > 0.85:
            warnings.append(
                f"{pairs[0]['a']} and {pairs[0]['b']} move together "
                f"({pairs[0]['correlation']}) - not two independent bets"
            )
        if var is not None and var * 100 > 3:
            warnings.append(f"1-day 95% VaR is {var * 100:.1f}% of the book")
        # §9.4: a number for a human to act on, not a trigger that acts for
        # them - the manual kill switch (api/app.py::engage_kill_switch) is
        # deliberately not automatic, and an auto-halt here would defeat that
        # same reasoning by another route.
        if mdd is not None and abs(mdd) * 100 > settings.max_drawdown_warning_pct:
            warnings.append(
                f"book is {abs(mdd) * 100:.1f}% off its peak - above the "
                f"{settings.max_drawdown_warning_pct:.0f}% watch threshold"
            )

        return PortfolioRisk(
            total_invested=round(invested, 2),
            current_value=round(current, 2),
            pnl_abs=round(current - invested, 2),
            pnl_pct=round((current / invested - 1) * 100, 2) if invested else 0.0,
            var_95=round(var * 100, 2) if var is not None else None,
            cvar_95=round(cvar * 100, 2) if cvar is not None else None,
            beta=round(beta, 2) if beta is not None else None,
            max_drawdown=round(mdd * 100, 2) if mdd is not None else None,
            concentration=concentration,
            top_correlations=pairs[:5],
            warnings=warnings,
        )

    # ------------------------------------------------------------------ rebalance

    def rebalance(self, healths: list[PositionHealth], risk: PortfolioRisk) -> list[dict]:
        """FR-506: what to trim and what to add, against the risk budget."""
        actions: list[dict] = []
        total = risk.current_value or 1.0

        for h in healths:
            weight = h.current_value / total * 100
            if h.verdict.value == "EXIT":
                actions.append({"symbol": h.symbol, "action": "EXIT", "qty": h.qty,
                                "reason": h.reason})
            elif h.verdict.value == "TRIM" or weight > 25:
                trim = int(h.qty * 0.4) if h.verdict.value == "TRIM" else int(
                    h.qty * (1 - 20 / max(weight, 1))
                )
                if trim > 0:
                    actions.append({
                        "symbol": h.symbol, "action": "TRIM", "qty": trim,
                        "reason": h.reason if h.verdict.value == "TRIM"
                        else f"position is {weight:.0f}% of the book",
                    })
            elif h.verdict.value == "ADD" and weight < 15:
                actions.append({"symbol": h.symbol, "action": "ADD",
                                "qty": max(1, int(h.qty * 0.3)), "reason": h.reason})
        return actions

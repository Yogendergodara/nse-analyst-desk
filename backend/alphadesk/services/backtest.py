"""Point-in-time backtest harness (spec FR-604, NFR-404).

The whole value of this file is what it refuses to do: at every simulated date
it passes an `as_of` bound to the data layer, so the engine can only see bars
that had already closed. Any accidental peek at the future turns a useless
strategy into a brilliant one, which is why `test_backtest.py` asserts the
absence of look-ahead directly rather than trusting the code to behave.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from alphadesk.algo import factors, ranker
from alphadesk.algo import ic as ic_mod
from alphadesk.algo import residual_momentum as resmom_mod
from alphadesk.algo import risk as riskmod
from alphadesk.compute import indicators as ind_mod
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import regime as regime_mod
from alphadesk.compute import screener
from alphadesk.domain.types import ScripStatus
from alphadesk.services.execution import simulate_partial_fill
from alphadesk.services.scoring import evaluate_path

log = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    date: datetime
    symbol: str
    entry: float
    stop: float
    target: float
    probability: float
    pct_return: float = 0.0
    cost_adjusted_return: float = 0.0
    benchmark_return: float = 0.0
    r_multiple: float = 0.0
    hit_target: bool = False
    hit_stop: bool = False
    correct: bool = False
    bars_held: int = 0
    gapped_through_stop: bool = False
    # B-3/B-4: what the entry bar could absorb, not what the sizer asked for.
    desired_qty: int = 0
    filled_qty: int = 0
    partial: bool = False


@dataclass
class BacktestResult:
    trades: list[BacktestTrade] = field(default_factory=list)
    rebalances: int = 0
    # Orders the entry bar could not fill at all. Counted, never booked as trades.
    unfilled: int = 0
    # Known ways this run is not what a live cycle would have computed.
    warnings: list[str] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None
    # {factor: {date: {symbol: value}}}, collected during the same walk so the
    # IC costs one dict per rebalance rather than a second pass over history.
    factor_panels: dict[str, dict] = field(default_factory=dict)
    forward_prices: dict[str, dict] = field(default_factory=dict)

    def factor_ic(self, horizon_days: int = 10, fdr: float = 0.10) -> dict:
        """Were the factors we ranked on actually predictive?

        A separate question from whether the trades made money, and the more
        fundamental one: a strategy can profit on a handful of lucky names
        while its signal has no cross-sectional information at all.
        """
        if not self.factor_panels:
            return {"measured": False, "reason": "no factor history was collected"}

        prices = pd.DataFrame(self.forward_prices).sort_index()
        if len(prices) < 3:
            return {"measured": False, "reason": "not enough rebalances to measure"}

        forward = ic_mod.forward_returns_from_prices(prices, horizon_days)
        panels = {
            name: pd.DataFrame(panel).sort_index()
            for name, panel in self.factor_panels.items()
        }
        reports = ic_mod.evaluate_factors(
            panels, forward, horizon_days=horizon_days, fdr=fdr
        )

        return {
            "measured": True,
            "warnings": self.warnings,
            "horizon_days": horizon_days,
            "fdr": fdr,
            "factors": {name: report.to_dict() for name, report in reports.items()},
            "survivors": sorted(n for n, r in reports.items() if r.survives_fdr),
            "note": (
                "p-values are corrected across every factor tested together. "
                "Testing five factors and reporting the best uncorrected finds "
                "a 'significant' one in pure noise about a third of the time."
            ),
        }

    def summary(self) -> dict:
        if not self.trades:
            return {"trades": 0, "unfilled_orders": self.unfilled} if self.unfilled else {"trades": 0}

        returns = np.array([t.cost_adjusted_return for t in self.trades])
        bench = np.array([t.benchmark_return for t in self.trades])
        equity = np.cumprod(1 + returns / 100)
        peak = np.maximum.accumulate(equity)
        mdd = float(((equity - peak) / peak).min()) * 100 if len(equity) > 1 else 0.0
        wins = [t for t in self.trades if t.correct]

        return {
            "trades": len(self.trades),
            "rebalances": self.rebalances,
            "win_rate": round(len(wins) / len(self.trades) * 100, 1),
            "avg_return_after_costs": round(float(returns.mean()), 3),
            "avg_benchmark_return": round(float(bench.mean()), 3),
            "avg_alpha": round(float(returns.mean() - bench.mean()), 3),
            "avg_r_multiple": round(float(np.mean([t.r_multiple for t in self.trades])), 3),
            "hit_target_pct": round(
                sum(1 for t in self.trades if t.hit_target) / len(self.trades) * 100, 1
            ),
            "hit_stop_pct": round(
                sum(1 for t in self.trades if t.hit_stop) / len(self.trades) * 100, 1
            ),
            "partial_fill_rate_pct": round(
                sum(1 for t in self.trades if t.partial) / len(self.trades) * 100, 1
            ),
            "unfilled_orders": self.unfilled,
            "warnings": self.warnings,
            "gapped_through_stop": sum(1 for t in self.trades if t.gapped_through_stop),
            "gap_rate_pct": round(
                sum(1 for t in self.trades if t.gapped_through_stop)
                / len(self.trades) * 100, 1
            ),
            "cumulative_return_pct": round((float(equity[-1]) - 1) * 100, 2),
            "max_drawdown_pct": round(mdd, 2),
            "sharpe_like": round(
                float(returns.mean() / returns.std()) if returns.std() > 1e-9 else 0.0, 2
            ),
        }


class Backtester:
    """Replays the deterministic funnel (stages 1-2) over history.

    The LLM layer is deliberately excluded: analyst opinions cannot be
    reconstructed for a past date without re-running them, and doing so would
    leak today's model behaviour into a historical decision.
    """

    def __init__(self, adapter, hold_sessions: int = 10, picks_per_rebalance: int = 5) -> None:
        self.adapter = adapter
        self.hold_sessions = hold_sessions
        self.picks_per_rebalance = picks_per_rebalance

    def run(
        self,
        start: datetime,
        end: datetime,
        step_sessions: int = 5,
        universe: list[str] | None = None,
    ) -> BacktestResult:
        result = BacktestResult(start=start, end=end)
        symbols = universe or [u["symbol"] for u in self.adapter.universe()]

        calendar = self.adapter.index_history(2000).index
        dates = [d for d in calendar if start <= d <= end]
        if not dates:
            return result

        # M-8: `fundamentals(symbol)` has no as_of, so every historical decision
        # is scored on TODAY's ratios. On real data that is look-ahead in the
        # value/quality/growth sleeves. Said out loud rather than left implicit.
        import inspect

        fundamentals = getattr(self.adapter, "fundamentals", None)
        if fundamentals is not None and "as_of" not in inspect.signature(fundamentals).parameters:
            result.warnings.append(
                "value/quality/growth factors use CURRENT fundamentals for past dates "
                "(adapter has no point-in-time fundamentals) - their backtested IC is "
                "look-ahead contaminated; the live cycle also uses financial statements "
                "this replay does not"
            )

        for i in range(0, len(dates), step_sessions):
            as_of = dates[i]
            picks, panel, closes = self._pick_at(as_of, symbols)

            # Recorded even when nothing was picked: a date the screen rejected
            # everything is still a valid observation of the factors.
            for name, values in panel.items():
                result.factor_panels.setdefault(name, {})[as_of] = values
            if closes:
                result.forward_prices[as_of] = closes

            if not picks:
                continue
            result.rebalances += 1

            for symbol, entry, stop, target, prob, desired_qty in picks:
                # forward window is strictly after the decision date. GAPS B-6:
                # adjusted for corporate actions, same as the series `_pick_at`
                # generated the pick from - an unadjusted forward window can
                # walk straight through an unadjusted split and score a
                # fabricated -50% day as the stop being hit.
                full, _ = ca_mod.adjusted_history(self.adapter, symbol, 2000)
                forward = full[full.index > as_of].head(self.hold_sessions)
                outcome = evaluate_path(entry, stop, target, forward)
                if outcome is None:
                    continue

                # B-3/B-4: the order is worked into the first forward bar only,
                # at the participation cap. Deliberately conservative - a real
                # desk could work it over several bars - and simple enough to
                # state. Zero fill is not a trade.
                filled_qty, partial = simulate_partial_fill(
                    desired_qty, float(forward["volume"].iloc[0])
                )
                if filled_qty <= 0:
                    result.unfilled += 1
                    continue

                index = self.adapter.index_history(2000)
                idx_fwd = index[index.index > as_of].head(outcome.bars_used)
                bench = (
                    (float(idx_fwd["close"].iloc[-1]) / float(idx_fwd["close"].iloc[0]) - 1) * 100
                    if len(idx_fwd) >= 2
                    else 0.0
                )

                result.trades.append(
                    BacktestTrade(
                        date=as_of, symbol=symbol, entry=entry, stop=stop, target=target,
                        probability=prob, pct_return=outcome.pct_return,
                        cost_adjusted_return=outcome.cost_adjusted_return,
                        benchmark_return=round(bench, 3), r_multiple=outcome.r_multiple,
                        hit_target=outcome.hit_target, hit_stop=outcome.hit_stop,
                        correct=outcome.correct, bars_held=outcome.bars_used,
                        gapped_through_stop=outcome.gapped_through_stop,
                        desired_qty=desired_qty, filled_qty=filled_qty, partial=partial,
                    )
                )

        return result

    def _pick_at(
        self, as_of: datetime, symbols: list[str]
    ) -> tuple[list[tuple[str, float, float, float, float, int]], dict, dict]:
        """Run stages 1-2 using only data available at `as_of`.

        Returns the picks, the factor values behind them, and the closing
        prices - the last two so the IC can be measured over the same walk.
        """
        index_df = self.adapter.index_history(2000)
        index_df = index_df[index_df.index <= as_of]           # NFR-404
        if len(index_df) < 220:
            return [], {}, {}
        bench = index_df["close"]

        inds, hists = {}, {}
        for symbol in symbols:
            # DI-1 (look-ahead) enforced upstream via as_of; GAPS B-6: adjusted
            # for corporate actions, same as the live cycle.
            df, _ = ca_mod.adjusted_history(self.adapter, symbol, 2000, as_of=as_of)
            if len(df) < 220:
                continue
            enriched = ind_mod.compute_all(df, bench.reindex(df.index).ffill().bfill())
            hists[symbol] = enriched
            inds[symbol] = ind_mod.latest_indicator_set(symbol, enriched)

        if not inds:
            return [], {}, {}

        breadth = 100 * sum(1 for v in inds.values() if v.close > v.ema200) / len(inds)
        vol = float(np.log(bench / bench.shift(1)).dropna().tail(20).std() * np.sqrt(252) * 100)
        market_regime, _ = regime_mod.classify(index_df, breadth, max(9.0, min(38.0, vol * 1.15)))

        statuses = {
            s: ScripStatus(
                symbol=s,
                avg_turnover_20d=float((hists[s]["close"] * hists[s]["volume"]).tail(20).mean()),
                impact_cost=0.05,
            )
            for s in inds
        }
        closes = {s: float(v.close) for s, v in inds.items()}

        candidates, _ = screener.screen(inds, statuses, market_regime, limit=50)
        if not candidates:
            return [], {}, closes

        from alphadesk.adapters.universe import sector_of

        syms = [c.symbol for c in candidates]
        # Without fundamentals the quality, value and growth sleeves fall back
        # to a single default for every stock: constant, therefore no ordering,
        # therefore three of the five sleeves contribute nothing. The IC report
        # showed them as nan, which is how this was found.
        fundamentals = {
            s: self.adapter.fundamentals(s)
            for s in syms
            if hasattr(self.adapter, "fundamentals")
        }
        fs = factors.compute(
            {s: inds[s] for s in syms}, {s: sector_of(s) for s in syms}, fundamentals,
        )
        pats = {s: pat_mod.detect(hists[s]) for s in syms}
        ranked = ranker.rank(syms, inds, fs, pats, market_regime, limit=self.picks_per_rebalance)

        # Every sleeve, plus the composite and the ranker's own output. The
        # composite being predictive while its parts are not - or the reverse -
        # is exactly the thing worth knowing.
        panel: dict[str, dict] = {
            name: {s: getattr(fs[s], name) for s in syms if s in fs}
            for name in ("momentum", "quality", "value", "low_vol", "growth", "composite")
        }
        panel["rank_probability"] = {
            c.symbol: c.probability
            for c in ranker.rank(syms, inds, fs, pats, market_regime, limit=len(syms))
        }
        # H24: residual momentum next to plain 12-1 momentum, over every name with history (not
        # just the screened ones), so the IC report tests the two side by side, BH-corrected with
        # the rest. Neither ranks anything here; this is where one would earn a place in a sleeve.
        panel["momentum_12_1"] = {s: resmom_mod.plain_momentum(h["close"]) for s, h in hists.items()}
        panel["residual_momentum"] = {
            s: resmom_mod.residual_momentum(h["close"], bench) for s, h in hists.items()}

        out = []
        for c in ranked:
            fvol = riskmod.forecast_volatility(hists[c.symbol]["close"].tail(120))
            profile = riskmod.build_profile(inds[c.symbol], pats[c.symbol], fvol)
            if profile.suggested_qty <= 0:
                continue
            out.append(
                (c.symbol, profile.entry, profile.stop_loss, profile.target1,
                 c.probability, profile.suggested_qty)
            )
        return out, panel, closes

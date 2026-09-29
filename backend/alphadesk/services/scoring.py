"""Outcome scoring and learned agent weights (spec P6, FR-601 to FR-605).

This is the loop that turns the platform from an opinion generator into
something measurable:

  1. every published recommendation is walked forward bar by bar to see whether
     the stop or the target was hit FIRST — comparing end prices would score a
     trade that fell 12% and recovered as a winner
  2. returns are net of transaction costs (STAT-1) and relative to the index
     (STAT-5), because in a bull market a coin flip looks like skill
  3. per-agent accuracy is computed per regime and shrunk toward the prior
     (STAT-2/3), so a twelve-sample slice cannot swing the fusion weights
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from alphadesk.data.store import Store
from alphadesk.domain.constants import round_trip_cost

log = logging.getLogger(__name__)

HORIZONS = {"1d": 1, "1w": 5, "1m": 21}       # in trading sessions
MIN_SAMPLES = 50                              # STAT-3 gate
PRIOR_HIT_RATE = 0.42                         # base rate for a 2R-before-1R setup
PRIOR_STRENGTH = 40.0                         # Beta-Binomial pseudo-observations
REFERENCE_NOTIONAL = 100_000.0                # cost drag is only meaningful at scale
ENTRY_TOLERANCE = 0.05                        # entry vs close at decision time


@dataclass(slots=True)
class Outcome:
    reco_id: str
    symbol: str
    bucket: str
    price: float
    pct_return: float
    cost_adjusted_return: float
    benchmark_return: float
    alpha: float
    r_multiple: float
    hit_target: bool
    hit_stop: bool
    correct: bool
    bars_used: int
    gapped_through_stop: bool = False


def evaluate_path(
    entry: float,
    stop: float,
    target: float,
    forward: pd.DataFrame,
    qty: int = 1,
) -> Outcome | None:
    """Walk forward bar by bar; whichever level is touched FIRST decides.

    A bar that spans both levels is scored as a stop. That is deliberately
    pessimistic: without intraday data we cannot know the order, and assuming
    the favourable one is how backtests flatter themselves.
    """
    if forward.empty:
        return None

    from alphadesk.services.execution import FillType, resolve_exit

    hit_target = hit_stop = False
    exit_price = float(forward["close"].iloc[-1])
    bars = len(forward)
    gapped = False

    for i, (_, bar) in enumerate(forward.iterrows(), start=1):
        fill = resolve_exit(bar, stop, target, i)
        if fill is None:
            continue

        exit_price, bars = fill.price, i
        if fill.fill_type == FillType.TARGET:
            hit_target = True
        else:
            # B-2: a gap through the stop fills at the OPEN, not at the stop.
            # Booking the stop price here removes exactly the losses that matter,
            # because overnight gaps are when stops fail.
            hit_stop = True
            gapped = fill.fill_type == FillType.GAP_THROUGH_STOP
        break

    pct = (exit_price / entry - 1) * 100

    # Costs include flat components (DP charge), which are meaningless against a
    # one-share notional — they would swamp the return and report a +3% winner as
    # a double-digit loss. Evaluate the cost drag at a realistic trade size.
    effective_qty = max(qty, 1)
    if entry * effective_qty < REFERENCE_NOTIONAL:
        effective_qty = max(1, int(REFERENCE_NOTIONAL // max(entry, 0.01)))

    buy_value = entry * effective_qty
    sell_value = exit_price * effective_qty
    costs = round_trip_cost(buy_value, sell_value)
    cost_adjusted = ((sell_value - buy_value - costs) / buy_value) * 100

    risk_per_share = max(entry - stop, entry * 0.001)
    r_multiple = (exit_price - entry) / risk_per_share

    return Outcome(
        reco_id="", symbol="", bucket="", price=round(exit_price, 2),
        pct_return=round(pct, 3), cost_adjusted_return=round(cost_adjusted, 3),
        benchmark_return=0.0, alpha=0.0, r_multiple=round(r_multiple, 3),
        hit_target=hit_target, hit_stop=hit_stop,
        correct=bool(hit_target or (not hit_stop and cost_adjusted > 0)),
        bars_used=bars, gapped_through_stop=gapped,
    )


class OutcomeScorer:
    def __init__(self, store: Store, adapter) -> None:
        self.store = store
        self.adapter = adapter

    async def score_due(self, now: datetime | None = None) -> list[Outcome]:
        """Evaluate every recommendation old enough for each horizon bucket."""
        now = now or datetime.now(timezone.utc)
        scored: list[Outcome] = []

        for bucket, sessions in HORIZONS.items():
            cutoff = now - timedelta(days=int(sessions * 1.5) + 1)
            pending = await self.store.pending_outcome_checks(bucket, cutoff)

            for reco in pending:
                outcome = self._score_one(reco, bucket, sessions, now)
                if outcome is None:
                    continue
                await self.store.save_outcome(
                    outcome.reco_id, bucket,
                    {
                        "price": outcome.price, "pct_return": outcome.pct_return,
                        "benchmark_return": outcome.benchmark_return,
                        "r_multiple": outcome.r_multiple,
                        "cost_adjusted_return": outcome.cost_adjusted_return,
                        "hit_target": outcome.hit_target, "hit_stop": outcome.hit_stop,
                        "correct": outcome.correct, "alpha": outcome.alpha,
                        "symbol": outcome.symbol,
                        "regime": reco.get("regime") or "all",
                        "agent_breakdown": reco.get("agent_breakdown"),
                        # What a model is trained on (GAPS C7): the inputs as they
                        # stood at decision time, and when that was.
                        "features": reco.get("features"),
                        "decided_at": reco.get("created_at"),
                    },
                )
                scored.append(outcome)

        return scored

    def _score_one(self, reco: dict, bucket: str, sessions: int, now: datetime) -> Outcome | None:
        symbol = reco["symbol"]
        created = reco["created_at"]
        if isinstance(created, str):
            created = datetime.fromisoformat(created.replace("Z", "+00:00"))

        history = self.adapter.history(symbol, 500)
        if history.empty:
            return None

        forward = history[history.index > created].head(sessions)
        if forward.empty:
            return None

        entry = float(reco["entry_high"])
        stop = float(reco["stop_loss"])
        target = float(reco["target1"])
        qty = int(reco.get("suggested_qty") or 1)

        # The entry must be consistent with what the market was doing when the
        # call was made. A clock skew or a bad backfill would otherwise produce
        # plausible-looking but meaningless accuracy numbers, which then feed
        # straight into the learned weights.
        prior = history[history.index <= created]
        if not prior.empty:
            reference = float(prior["close"].iloc[-1])
            if reference > 0 and abs(entry - reference) / reference > ENTRY_TOLERANCE:
                log.warning(
                    "skipping outcome for %s: entry %.2f is %.1f%% away from the close at "
                    "decision time (%.2f) - inconsistent data, not a real result",
                    symbol, entry, abs(entry - reference) / reference * 100, reference,
                )
                return None

        outcome = evaluate_path(entry, stop, target, forward, qty)
        if outcome is None:
            return None

        # STAT-5: score against the index over the identical window
        index = self.adapter.index_history(500)
        idx_window = index[index.index > created].head(outcome.bars_used)
        if len(idx_window) >= 2:
            bench = (float(idx_window["close"].iloc[-1]) / float(idx_window["close"].iloc[0]) - 1) * 100
        else:
            bench = 0.0

        outcome.reco_id = str(reco["id"])
        outcome.symbol = symbol
        outcome.bucket = bucket
        outcome.benchmark_return = round(bench, 3)
        outcome.alpha = round(outcome.cost_adjusted_return - bench, 3)
        return outcome


# --------------------------------------------------------------------- weights


def shrink(hits: int, n: int, prior: float = PRIOR_HIT_RATE, strength: float = PRIOR_STRENGTH) -> float:
    """Beta-Binomial posterior mean. Small n stays near the prior (STAT-2)."""
    return (hits + prior * strength) / (n + strength)


def brier_score(predictions: list[tuple[float, bool]]) -> float:
    """Mean squared error of probability forecasts. Lower is better."""
    if not predictions:
        return 0.25
    return float(np.mean([(p - (1.0 if o else 0.0)) ** 2 for p, o in predictions]))


class WeightLearner:
    """Turns measured outcomes into the Chief Agent's fusion weights (FR-603)."""

    def __init__(self, store: Store) -> None:
        self.store = store

    async def recompute(self, window_days: int = 90, now: datetime | None = None) -> list[dict]:
        now = now or datetime.now(timezone.utc)
        outcomes = await self.store.get_outcomes(since=now - timedelta(days=window_days))
        if not outcomes:
            return []

        # {(agent, regime): [(agent_score, was_correct), ...]}
        buckets: dict[tuple[str, str], list[tuple[float, bool]]] = {}
        for row in outcomes:
            breakdown = row.get("agent_breakdown") or {}
            if isinstance(breakdown, str):
                import json
                breakdown = json.loads(breakdown)
            regime = row.get("regime", "all") or "all"
            correct = bool(row.get("correct"))
            for agent, stats in breakdown.items():
                score = float(stats.get("score", 50)) if isinstance(stats, dict) else float(stats)
                buckets.setdefault((agent, regime), []).append((score, correct))

        rows: list[dict] = []
        for (agent, regime), samples in buckets.items():
            n = len(samples)
            # an agent "called it" when it scored above neutral
            calls = [(s, c) for s, c in samples if s >= 55]
            hits = sum(1 for _, c in calls if c)
            hit_rate = shrink(hits, len(calls)) if calls else PRIOR_HIT_RATE

            brier = brier_score([(min(max(s / 100, 0.01), 0.99), c) for s, c in samples])
            avg_r = float(np.mean([1.0 if c else -0.5 for _, c in samples]))

            # weight scales with skill above the base rate, bounded either way
            raw = 1.0 + (hit_rate - PRIOR_HIT_RATE) * 4.0
            weight = float(np.clip(raw, 0.4, 2.0))

            rows.append({
                "agent": agent, "regime": regime, "sector": "all",
                "window_days": window_days, "n": n, "hit_rate": round(hit_rate, 4),
                "brier": round(brier, 4), "avg_r": round(avg_r, 3),
                "weight": round(weight, 3),
            })

        await self.store.save_agent_accuracy(rows)
        log.info("recomputed weights for %d agent/regime slices", len(rows))
        return rows


def summarise(outcomes: list[dict]) -> dict:
    """Headline accuracy numbers for the dashboard (FR-605)."""
    if not outcomes:
        return {"n": 0}

    correct = [bool(o.get("correct")) for o in outcomes]
    returns = [float(o.get("cost_adjusted_return") or 0) for o in outcomes]
    bench = [float(o.get("benchmark_return") or 0) for o in outcomes]
    r_multiples = [float(o.get("r_multiple") or 0) for o in outcomes]

    equity = np.cumprod([1 + r / 100 for r in returns])
    peak = np.maximum.accumulate(equity)
    max_dd = float(((equity - peak) / peak).min()) * 100 if len(equity) > 1 else 0.0

    return {
        "n": len(outcomes),
        "win_rate": round(sum(correct) / len(correct) * 100, 1),
        "avg_return_after_costs": round(float(np.mean(returns)), 2),
        "avg_benchmark_return": round(float(np.mean(bench)), 2),
        "avg_alpha": round(float(np.mean(returns) - np.mean(bench)), 2),
        "avg_r_multiple": round(float(np.mean(r_multiples)), 2),
        "hit_target_pct": round(
            sum(1 for o in outcomes if o.get("hit_target")) / len(outcomes) * 100, 1
        ),
        "hit_stop_pct": round(
            sum(1 for o in outcomes if o.get("hit_stop")) / len(outcomes) * 100, 1
        ),
        "max_drawdown_pct": round(max_dd, 2),
        "cumulative_return_pct": round((float(equity[-1]) - 1) * 100, 2),
    }

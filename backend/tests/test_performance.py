"""Performance and resilience tests (P7).

These assert the latency budget from spec 3.1 rather than describing it. They
run against the mock adapter, so the absolute numbers are generous — the point
is to catch an order-of-magnitude regression, not to certify production timing.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.orchestrator import fan_out
from alphadesk.algo import evidence
from alphadesk.algo import risk as riskmod
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import screener
from alphadesk.domain.types import Regime, ScripStatus
from alphadesk.observability import Metrics, metrics


@pytest.fixture(scope="module")
def loaded():
    """A warm universe: indicators precomputed, as they would be in production."""
    adapter = get_adapter("mock", 120)
    bench = adapter.index_history(400)["close"]
    inds, hists = {}, {}
    for u in adapter.universe():
        df = adapter.history(u["symbol"], 400)
        if len(df) < 210:
            continue
        enriched = ind_mod.compute_all(df, bench.reindex(df.index).ffill().bfill())
        hists[u["symbol"]] = enriched
        inds[u["symbol"]] = ind_mod.latest_indicator_set(u["symbol"], enriched)
    return adapter, inds, hists


# ------------------------------------------------------------------ latency


def test_stage1_screen_is_fast(loaded):
    """NFR-103: the screen must not be the bottleneck."""
    _, inds, _ = loaded
    statuses = {s: ScripStatus(symbol=s, avg_turnover_20d=1e9) for s in inds}

    started = time.perf_counter()
    screener.screen(inds, statuses, Regime.NEUTRAL, limit=50)
    elapsed_ms = (time.perf_counter() - started) * 1000

    per_1000 = elapsed_ms / len(inds) * 1000
    assert per_1000 < 2000, f"screen would take {per_1000:.0f}ms per 1000 symbols"


def test_indicator_recompute_is_under_budget(loaded):
    """NFR-102: < 20ms per symbol."""
    adapter, _, _ = loaded
    df = adapter.history("RELIANCE", 400)

    started = time.perf_counter()
    for _ in range(5):
        ind_mod.compute_all(df)
    per_symbol_ms = (time.perf_counter() - started) * 1000 / 5

    assert per_symbol_ms < 100, f"indicator recompute took {per_symbol_ms:.1f}ms"


def test_pattern_detection_is_bounded(loaded):
    _, _, hists = loaded
    sample = list(hists.values())[:20]

    started = time.perf_counter()
    for df in sample:
        pat_mod.detect(df)
    per_symbol_ms = (time.perf_counter() - started) * 1000 / len(sample)

    assert per_symbol_ms < 100, f"pattern detection took {per_symbol_ms:.1f}ms/symbol"


def test_evidence_pack_construction_is_cheap(loaded):
    """NFR-103c: < 30ms per (symbol, agent)."""
    _, inds, hists = loaded
    symbol = next(iter(inds))
    ind = inds[symbol]
    profile = riskmod.build_profile(ind, [], 30.0)

    started = time.perf_counter()
    for _ in range(50):
        evidence.build(
            agent="technical", ind=ind, patterns=[], factors=None, risk=profile,
            status=ScripStatus(symbol=symbol, avg_turnover_20d=1e9), regime=Regime.NEUTRAL,
            regime_detail={"breadth_pct": 55}, sector="IT",
        )
    per_pack_ms = (time.perf_counter() - started) * 1000 / 50

    assert per_pack_ms < 30, f"evidence pack took {per_pack_ms:.2f}ms"


def test_evidence_pack_stays_within_its_token_budget(loaded):
    """NFR-706a: a pack that grows unbounded reintroduces the latency problem."""
    _, inds, _ = loaded
    ind = next(iter(inds.values()))
    profile = riskmod.build_profile(ind, [], 30.0)

    for agent in ["technical", "fundamental", "news", "macro", "risk"]:
        pack = evidence.build(
            agent=agent, ind=ind, patterns=[], factors=None, risk=profile,
            status=ScripStatus(symbol=ind.symbol, avg_turnover_20d=1e9),
            regime=Regime.NEUTRAL, regime_detail={"breadth_pct": 55}, sector="IT",
            fundamentals={"pe": 22.0, "roce": 18.0, "sector_pe": 28.0},
            news=[{"headline": "x" * 80, "sentiment": 0.4, "materiality": 4}] * 5,
        )
        rendered = evidence.render_for_prompt(pack)
        approx_tokens = len(rendered) / 4
        assert approx_tokens < pack.token_budget, (
            f"{agent} pack is ~{approx_tokens:.0f} tokens, budget {pack.token_budget}"
        )


# ------------------------------------------------------------------ resilience


async def test_fan_out_cancels_work_at_the_deadline(loaded):
    """ORCH-1: an overrunning analyst is cancelled, not left burning tokens."""
    _, inds, _ = loaded
    symbol = next(iter(inds))
    ind = inds[symbol]
    pack = evidence.build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30.0),
        status=ScripStatus(symbol=symbol, avg_turnover_20d=1e9), regime=Regime.NEUTRAL,
        regime_detail={}, sector="IT",
    )
    packs = {symbol: {a: pack for a in
                      ["technical", "fundamental", "news", "macro", "risk"]}}

    started = time.perf_counter()
    result = await fan_out(packs, deadline=0.5)
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0, f"fan-out overran its deadline: {elapsed:.2f}s"
    # every symbol still receives five opinions, even if some were substituted
    assert len(result.verdicts[symbol]) == 5


async def test_a_slow_analyst_does_not_block_the_others(monkeypatch, loaded):
    _, inds, _ = loaded
    symbol = next(iter(inds))
    ind = inds[symbol]
    pack = evidence.build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30.0),
        status=ScripStatus(symbol=symbol, avg_turnover_20d=1e9), regime=Regime.NEUTRAL,
        regime_detail={}, sector="IT",
    )

    import alphadesk.agents.orchestrator as orch
    from alphadesk.algo.validator import ValidationReport

    async def slow_analyst(agent, p):
        if agent == "news":
            await asyncio.sleep(10)
        return orch.algo_verdict(agent, p), ValidationReport()

    monkeypatch.setattr(orch, "run_analyst", slow_analyst)

    packs = {symbol: {a: pack for a in
                      ["technical", "fundamental", "news", "macro", "risk"]}}
    result = await orch.fan_out(packs, deadline=0.4)

    assert "news" in result.timed_out
    assert {"technical", "fundamental", "macro", "risk"} <= result.completed
    assert len(result.verdicts[symbol]) == 5, "the timed-out analyst is substituted, not dropped"


def test_quorum_thresholds_behave():
    from alphadesk.agents.orchestrator import FanOutResult

    r = FanOutResult(completed={"technical", "fundamental", "macro", "risk"})
    assert r.quorum_met and r.usable

    r = FanOutResult(completed={"technical", "fundamental", "macro"})
    assert not r.quorum_met and r.usable

    r = FanOutResult(completed={"technical"})
    assert not r.quorum_met and not r.usable


# ------------------------------------------------------------------ metrics


def test_metrics_render_in_prometheus_format():
    m = Metrics()
    m.inc("test_total", help="a counter", agent="technical")
    m.gauge("test_gauge", 42.0, help="a gauge")
    m.observe("test_latency_ms", 120.0, help="a histogram")

    text = m.render()
    assert "# TYPE test_total counter" in text
    assert 'test_total{agent="technical"} 1.0' in text
    assert "# TYPE test_latency_ms histogram" in text
    assert 'test_latency_ms_bucket{le="250"} 1' in text
    assert "test_latency_ms_count 1" in text


def test_histogram_quantiles_track_the_distribution():
    m = Metrics()
    for value in [10] * 90 + [5000] * 10:
        m.observe("lat_ms", value)

    snapshot = m.snapshot()["latency_ms"]["lat_ms"]
    assert snapshot["count"] == 100
    assert snapshot["p50"] <= 25
    assert snapshot["p99"] >= 1000


def test_cycle_metrics_capture_the_hallucination_rate():
    from alphadesk.domain.types import CycleResult
    from alphadesk.observability import record_cycle

    metrics.reset()
    record_cycle(
        CycleResult(
            run_id="x", started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc), regime=Regime.NEUTRAL,
            universe_size=500, screened=50, ranked=15, picks=[],
            stage_timings_ms={"stage1_screen": 120.0},
            agent_stats={"validator_rejection_rate": 0.03, "timed_out": ["news"]},
        )
    )
    text = metrics.render()
    assert "alphadesk_validator_rejection_rate" in text
    assert "alphadesk_agent_timeouts_total" in text
    metrics.reset()

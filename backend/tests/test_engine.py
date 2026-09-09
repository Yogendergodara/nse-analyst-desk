"""Tests for the deterministic core.

These matter more than usual here: every number the product shows comes from
this layer, so a bug is a wrong recommendation, not a cosmetic glitch.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import risk as riskmod
from alphadesk.algo.evidence import build, render_for_prompt
from alphadesk.algo.validator import validate
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import regime as regime_mod
from alphadesk.compute import screener
from alphadesk.domain.constants import breakeven_move_pct, round_trip_cost
from alphadesk.domain.types import (
    AgentVerdict,
    Claim,
    EvidencePack,
    Fact,
    IndicatorSet,
    Pattern,
    Regime,
    ScripStatus,
)


def _frame(n: int = 300, drift: float = 0.0006, seed: int = 7) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    rets = r.normal(drift, 0.015, n)
    close = 1000 * np.exp(np.cumsum(rets))
    idx = pd.DatetimeIndex(
        [datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(n)]
    )
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": r.integers(1e5, 1e6, n),
        },
        index=idx,
    )


# ------------------------------------------------------------------ indicators


def test_rsi_bounds_and_direction():
    up = pd.Series(np.linspace(100, 200, 120))
    down = pd.Series(np.linspace(200, 100, 120))
    # a monotonic advance has no down moves at all: RSI 100, not "neutral"
    assert ind_mod.rsi(up).iloc[-1] == 100.0
    assert ind_mod.rsi(down).iloc[-1] == 0.0
    mixed = pd.Series(np.random.default_rng(1).normal(0, 1, 200).cumsum() + 100)
    assert 0 <= ind_mod.rsi(mixed).iloc[-1] <= 100


def test_ema_tracks_and_lags_price():
    s = pd.Series(np.linspace(100, 200, 200))
    fast, slow = ind_mod.ema(s, 10), ind_mod.ema(s, 50)
    assert fast.iloc[-1] > slow.iloc[-1]      # faster EMA leads in an uptrend
    assert fast.iloc[-1] < s.iloc[-1]         # both still lag price


def test_compute_all_produces_every_column():
    out = ind_mod.compute_all(_frame())
    for col in ["rsi14", "macd_hist", "ema200", "atr14", "adx14", "vwap", "realised_vol"]:
        assert col in out
        assert out[col].notna().all(), f"{col} has NaNs"


def test_indicator_snapshot_uses_last_closed_candle():
    df = ind_mod.compute_all(_frame())
    snap = ind_mod.latest_indicator_set("TEST", df)
    assert snap.close == pytest.approx(float(df["close"].iloc[-1]))


# ------------------------------------------------------------------ patterns


def test_pivots_found_on_a_synthetic_zigzag():
    # a clean zigzag with distinct turning points
    s = pd.Series([10, 12, 15, 11, 8, 12, 17, 13, 9, 14, 19, 15, 11] * 4, dtype=float)
    highs, lows = pat_mod.find_pivots(s, 2, 2)
    assert highs and lows
    assert all(s.iloc[h] >= s.iloc[h - 1] for h in highs)
    assert all(s.iloc[lo] <= s.iloc[lo - 1] for lo in lows)


def test_support_and_resistance_bracket_price():
    df = ind_mod.compute_all(_frame())
    sr = pat_mod.support_resistance(df)
    last = float(df["close"].iloc[-1])
    assert all(lvl["level"] <= last for lvl in sr["support"])
    assert all(lvl["level"] > last for lvl in sr["resistance"])


def test_pattern_detection_is_deterministic():
    df = ind_mod.compute_all(_frame())
    assert [p.name for p in pat_mod.detect(df)] == [p.name for p in pat_mod.detect(df)]


# ------------------------------------------------------------------ regime


def test_regime_classification_extremes():
    up = ind_mod.compute_all(_frame(drift=0.0015))
    down = ind_mod.compute_all(_frame(drift=-0.0015, seed=11))
    assert regime_mod.classify(up, 70, 11)[0] is Regime.RISK_ON
    assert regime_mod.classify(down, 30, 25)[0] is Regime.RISK_OFF


# ------------------------------------------------------------------ costs


def test_round_trip_cost_is_material_and_bounded():
    value = 100_000.0
    cost = round_trip_cost(value, value)
    pct = cost / value * 100
    assert 0.15 < pct < 0.60, f"unrealistic round-trip cost {pct:.3f}%"


def test_breakeven_move_is_positive():
    assert breakeven_move_pct(1500, 50) > 0


# ------------------------------------------------------------------ risk


def _indicators(close: float = 1000.0, **kw) -> IndicatorSet:
    base = dict(
        symbol="TEST", ts=datetime.now(timezone.utc), close=close, rsi14=58, macd=2.0,
        macd_signal=1.0, macd_hist=1.0, ema20=close * 0.98, ema50=close * 0.95,
        ema200=close * 0.90, atr14=close * 0.02, adx14=28, bb_upper=close * 1.05,
        bb_lower=close * 0.95, vwap=close, volume_ratio_20d=1.8, rel_strength=6.0,
        dist_from_52w_high=-3.0, realised_vol=28.0,
    )
    base.update(kw)
    return IndicatorSet(**base)


def test_stop_is_below_entry_and_targets_above():
    p = riskmod.build_profile(_indicators(), [], forecast_vol=30)
    assert p.stop_loss < p.entry < p.target1 < p.target2
    assert p.risk_reward == pytest.approx(2.0, abs=0.01)


def test_position_size_respects_the_risk_budget():
    p = riskmod.build_profile(_indicators(), [], forecast_vol=30, capital=1_000_000, risk_pct=0.01)
    assert p.capital_at_risk <= 10_000 * 1.01
    assert p.suggested_qty * p.entry <= 1_000_000 * 0.20 + 1


def test_high_volatility_widens_the_stop():
    calm = riskmod.build_profile(_indicators(), [], forecast_vol=20)
    wild = riskmod.build_profile(_indicators(), [], forecast_vol=70)
    assert wild.stop_loss < calm.stop_loss
    assert any("volatility" in w for w in wild.warnings)


def test_entry_and_stop_are_rounded_to_the_nse_tick_not_paise():
    """§9.3: size_position() existed, tested, with no caller - build_profile
    used to round to paise (0.01) instead of the real NSE tick (0.05)."""
    p = riskmod.build_profile(_indicators(close=1000.37), [], forecast_vol=30)

    def _on_tick(price: float) -> bool:
        return abs(round(price / 0.05) * 0.05 - price) < 1e-9

    assert _on_tick(p.entry) and _on_tick(p.stop_loss)


def test_low_average_daily_volume_caps_the_position_size():
    """§9.3: `size_position`'s ADV-participation cap, now actually reachable -
    an illiquid name must not be sized as if it were freely tradeable."""
    ind = _indicators()
    liquid_status = ScripStatus(symbol="TEST", avg_turnover_20d=ind.close * 100_000)
    illiquid_status = ScripStatus(symbol="TEST", avg_turnover_20d=ind.close * 1_000)

    liquid = riskmod.build_profile(ind, [], forecast_vol=30, status=liquid_status)
    illiquid = riskmod.build_profile(ind, [], forecast_vol=30, status=illiquid_status)

    assert illiquid.suggested_qty < liquid.suggested_qty
    assert any("average daily volume" in w for w in illiquid.warnings)


def test_no_status_means_no_adv_cap_applied():
    """Backward compatible: a caller that cannot supply turnover data (the
    backtest path, today) must size exactly as it did before this wiring."""
    p = riskmod.build_profile(_indicators(), [], forecast_vol=30)
    assert not any("average daily volume" in w for w in p.warnings)


def test_var_is_positive_and_cvar_is_worse():
    r = np.random.default_rng(3).normal(0.0005, 0.02, 500)
    var, cvar = riskmod.historical_var(r)
    assert var > 0 and cvar >= var


def test_diversify_drops_a_perfectly_correlated_name():
    base = pd.Series(np.random.default_rng(5).normal(0, 0.01, 120))
    returns = {"A": base, "B": base * 1.0001, "C": pd.Series(np.random.default_rng(6).normal(0, 0.01, 120))}
    corr = riskmod.correlation_matrix(returns)
    kept = riskmod.diversify(["A", "B", "C"], corr)
    assert "A" in kept and "B" not in kept and "C" in kept


# ------------------------------------------------------------------ screener


def test_screener_vetoes_surveillance_names():
    inds = {"GOOD": _indicators(), "BAD": _indicators()}
    statuses = {
        "GOOD": ScripStatus(symbol="GOOD", avg_turnover_20d=1e9, impact_cost=0.05),
        "BAD": ScripStatus(symbol="BAD", avg_turnover_20d=1e9, impact_cost=0.05, asm_stage="ST-I"),
    }
    passed, rejected = screener.screen(inds, statuses, Regime.NEUTRAL)
    symbols = [c.symbol for c in passed]
    assert "GOOD" in symbols and "BAD" not in symbols
    assert "ASM" in rejected["BAD"]


def test_screener_rejects_illiquid_names_with_a_reason():
    inds = {"THIN": _indicators()}
    statuses = {"THIN": ScripStatus(symbol="THIN", avg_turnover_20d=1_000.0, impact_cost=0.05)}
    passed, rejected = screener.screen(inds, statuses, Regime.NEUTRAL)
    assert not passed
    assert "liquidity" in rejected["THIN"]


# ------------------------------------------- evidence packs and the hallucination gate


def _pack() -> EvidencePack:
    now = datetime.now(timezone.utc)
    return EvidencePack(
        symbol="TEST", agent="technical", as_of=now, regime=Regime.NEUTRAL, sector="IT",
        facts=[
            Fact(id="f1", metric="rsi14", value=61.2, src="t", as_of=now),
            Fact(id="f2", metric="volume_ratio_20d", value=2.4, unit="x", src="t", as_of=now),
        ],
    )


def test_validator_accepts_a_properly_cited_claim():
    v = AgentVerdict(
        agent="technical", symbol="TEST", score=70, confidence=0.7,
        key_points=[Claim(claim="RSI at 61.2 is constructive", cites=["f1"])],
    )
    out, report = validate(v, _pack())
    assert len(out.key_points) == 1 and not report.rejected


def test_validator_rejects_an_invented_number():
    v = AgentVerdict(
        agent="technical", symbol="TEST", score=90, confidence=0.9,
        key_points=[Claim(claim="Revenue grew 34.7% last year", cites=["f1"])],
    )
    out, report = validate(v, _pack())
    assert not out.key_points
    assert "unsupported number" in report.reasons[0]
    assert out.abstain is True      # a verdict stripped of evidence is not a verdict


def test_validator_rejects_uncited_and_unknown_ids():
    v = AgentVerdict(
        agent="technical", symbol="TEST", score=80, confidence=0.8,
        key_points=[
            Claim(claim="Looks strong", cites=[]),
            Claim(claim="Cheap versus peers", cites=["f99"]),
        ],
    )
    out, report = validate(v, _pack())
    assert not out.key_points and len(report.rejected) == 2
    assert report.rejection_rate == 1.0


def test_evidence_pack_scoping_is_enforced():
    """The permission matrix must hold at the data level, not by convention."""
    ind = _indicators()
    kwargs = dict(
        ind=ind, patterns=[Pattern(name="bull_flag", direction="bullish", confidence=0.7)],
        factors=None, risk=riskmod.build_profile(ind, [], 30),
        status=ScripStatus(symbol="TEST", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={"breadth_pct": 60}, sector="IT",
        fundamentals={"pe": 22.0, "roce": 18.0}, news=[],
    )
    technical = build(agent="technical", **kwargs)
    fundamental = build(agent="fundamental", **kwargs)

    tech_metrics = {f.metric for f in technical.facts}
    fund_metrics = {f.metric for f in fundamental.facts}

    assert "rsi14" in tech_metrics and "pe" not in tech_metrics
    assert "pe" in fund_metrics and "rsi14" not in fund_metrics


def test_build_applies_conflicting_fact_resolution(monkeypatch):
    """AG-7: `resolve_conflicting_facts` existed, tested in isolation, with no
    caller into `build()` - prove the pack is actually run through it. No
    agent grants overlapping fact categories today, so this never fires in
    practice yet; the point is that a future AGENT_FACTS change that does
    overlap two categories must not silently hand an agent two contradictory
    values for one metric."""
    import alphadesk.algo.evidence as evidence_mod

    captured: dict = {}

    def fake_resolve(facts):
        captured["fact_count_seen"] = len(facts)
        return facts[:2], [{"metric": "fake", "reason": "test"}]

    monkeypatch.setattr(evidence_mod, "resolve_conflicting_facts", fake_resolve)

    ind = _indicators()
    build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30),
        status=ScripStatus(symbol="TEST", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT",
        fundamentals={}, news=[],
    )

    assert captured.get("fact_count_seen", 0) > 0  # resolve_conflicting_facts was invoked


def test_build_applies_the_evidence_pack_fact_cap(monkeypatch):
    """AG-9: `cap_facts` existed, tested in isolation, with no caller into
    `build()` - prove the pack actually gets trimmed through it, not just that
    the function works when called directly."""
    import alphadesk.algo.evidence as evidence_mod

    captured: dict = {}

    def fake_cap(facts, limit=evidence_mod.MAX_FACTS_PER_PACK):
        captured["fact_count_before_cap"] = len(facts)
        return facts[:1], [f.metric for f in facts[1:]]

    monkeypatch.setattr(evidence_mod, "cap_facts", fake_cap)

    ind = _indicators()
    pack = build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30),
        status=ScripStatus(symbol="TEST", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT",
        fundamentals={}, news=[],
    )

    assert captured.get("fact_count_before_cap", 0) > 1  # cap_facts was actually invoked
    assert len(pack.facts) == 1                          # and build() used its result


def test_an_unmeasured_fundamental_or_news_item_is_omitted_not_crashed():
    """The failure this test exists for: the real (yfinance) adapter always
    carries `"roce": None` and frequently `"debt_equity"/"pe"/"promoter_pledge":
    None` too - present as a key, unmeasured as a value. `key in fundamentals`
    followed by `float(fundamentals[key])` crashed the entire cycle
    (`TypeError: float() argument ... NoneType`) the moment real, sparse
    fundamentals reached `evidence.build`. Same shape for news: a headline the
    sentiment lexicon does not recognise carries `sentiment=None`, and
    formatting that with `:+.2f` crashed too. An unmeasured fact must be
    omitted from the pack, never fabricated and never a crash."""
    ind = _indicators()
    fundamental = build(
        agent="fundamental", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30),
        status=ScripStatus(symbol="TEST", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT",
        fundamentals={"pe": None, "roce": None, "debt_equity": None, "sector_pe": None},
        news=[],
    )
    assert not any(f.metric in {"pe", "roce", "debt_equity", "sector_median_pe"}
                   for f in fundamental.facts)

    news_pack = build(
        agent="news", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30),
        status=ScripStatus(symbol="TEST", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT",
        fundamentals={},
        news=[{"headline": "unremarkable update", "sentiment": None, "materiality": None}],
    )
    news_fact = next(f for f in news_pack.facts if f.metric.startswith("news:"))
    assert "unmeasured" in str(news_fact.value)


def test_prompt_rendering_stays_within_budget():
    pack = _pack()
    rendered = render_for_prompt(pack)
    assert "[f1]" in rendered and "rsi14" in rendered
    assert len(rendered) < pack.token_budget * 4     # rough chars-per-token bound

"""The five analyst agents.

Each has exactly one mandate, sees only its permitted facts, and every response
passes the validator before it counts. When the LLM is unavailable each analyst
falls back to a deterministic scorer over the same Evidence Pack — so the desk
still produces five independent opinions, just without narrative.
"""

from __future__ import annotations

import logging

from alphadesk.agents.base import LLMUnavailable, get_llm
from alphadesk.agents.prompts import analyst_system
from alphadesk.algo.evidence import render_for_prompt
from alphadesk.algo.validator import ValidationReport, validate
from alphadesk.config import settings
from alphadesk.domain.types import AgentVerdict, Claim, EvidencePack

log = logging.getLogger(__name__)

ANALYSTS = ["technical", "fundamental", "news", "macro", "risk"]


# ------------------------------------------------------------------ algo fallback


def _fact(pack: EvidencePack, metric: str) -> float | None:
    for f in pack.facts:
        if f.metric == metric and isinstance(f.value, (int, float)):
            return float(f.value)
    return None


def _fact_id(pack: EvidencePack, metric: str) -> str | None:
    for f in pack.facts:
        if f.metric == metric:
            return f.id
    return None


def algo_verdict(agent: str, pack: EvidencePack) -> AgentVerdict:
    """Deterministic scorer used when the LLM layer is off or has failed.

    Scores from the same facts the LLM would have seen, so the two paths are
    directly comparable — which is what makes algo-only mode trustworthy rather
    than a stub.
    """
    score, points = 50.0, []

    def cite(metric: str, text: str) -> None:
        fid = _fact_id(pack, metric)
        if fid:
            points.append(Claim(claim=text, cites=[fid]))

    if agent == "technical":
        v = _fact(pack, "close_vs_ema200")
        if v is not None:
            score += 14 if v > 0 else -16
            cite("close_vs_ema200", f"Trading {v:+.1f}% versus its 200-EMA")
        adx = _fact(pack, "adx14")
        if adx is not None and adx > 22:
            score += 9
            cite("adx14", f"ADX at {adx:.0f} indicates a trending market")
        vr = _fact(pack, "volume_ratio_20d")
        if vr is not None and vr > 1.5:
            score += 9
            cite("volume_ratio_20d", f"Volume running at {vr:.1f}x the 20-day average")
        rs = _fact(pack, "rel_strength_3m")
        if rs is not None:
            score += max(-12, min(12, rs))
            cite("rel_strength_3m", f"Three-month relative strength {rs:+.1f}% versus the index")
        rsi = _fact(pack, "rsi14")
        if rsi is not None and rsi > 78:
            score -= 10
            cite("rsi14", f"RSI at {rsi:.0f} is stretched")

    elif agent == "fundamental":
        pe, spe = _fact(pack, "pe"), _fact(pack, "sector_median_pe")
        if pe and spe:
            disc = (pe / spe - 1) * 100
            score += max(-14, min(14, -disc / 4))
            cite("pe", f"P/E of {pe:.1f} versus a sector median near {spe:.0f}")
        roce = _fact(pack, "roce")
        if roce is not None:
            score += max(-10, min(14, (roce - 15) * 0.8))
            cite("roce", f"Return on capital employed at {roce:.1f}%")
        de = _fact(pack, "debt_equity")
        if de is not None and de > 1.0:
            score -= 10
            cite("debt_equity", f"Debt-to-equity of {de:.2f} is elevated")
        g = _fact(pack, "rev_growth_yoy")
        if g is not None:
            score += max(-8, min(12, (g - 8) * 0.5))
            cite("rev_growth_yoy", f"Revenue growing {g:.1f}% year on year")
        pl = _fact(pack, "promoter_pledge")
        if pl is not None and pl > 15:
            score -= 12
            cite("promoter_pledge", f"Promoter pledge at {pl:.1f}% is a governance flag")

    elif agent == "news":
        items = [f for f in pack.facts if f.metric.startswith("news:")]
        if not items:
            return AgentVerdict(
                agent=agent, symbol=pack.symbol, score=50, confidence=0.35, abstain=False,
                key_points=[], source="algo",
            )
        net = 0.0
        for f in items:
            raw = str(f.value)
            try:
                sent = float(raw.split("sentiment")[1].split(",")[0])
                mat = float(raw.split("materiality")[1])
            except (IndexError, ValueError):
                continue
            net += sent * (mat / 5)
            points.append(Claim(claim=f.metric[5:].strip(), cites=[f.id]))
        score += max(-25, min(25, net * 30))

    elif agent == "macro":
        regime = next((f for f in pack.facts if f.metric == "market_regime"), None)
        if regime:
            val = str(regime.value)
            score += 12 if val == "risk_on" else (-15 if val == "risk_off" else 0)
            points.append(Claim(claim=f"Market regime is {val}", cites=[regime.id]))
        breadth = _fact(pack, "regime:breadth_pct")
        if breadth is not None:
            score += max(-10, min(10, (breadth - 50) / 3))
            cite("regime:breadth_pct", f"Market breadth at {breadth:.0f}% above the 200-EMA")
        rs = _fact(pack, "rel_strength_3m")
        if rs is not None:
            score += max(-8, min(8, rs / 2))
            cite("rel_strength_3m", f"Relative strength {rs:+.1f}% against the index")

    elif agent == "risk":
        rr = _fact(pack, "risk_reward")
        if rr is not None:
            score += 18 if rr >= settings.min_risk_reward else -22
            cite("risk_reward", f"Risk-reward of {rr:.2f} against a {settings.min_risk_reward} floor")
        vol = _fact(pack, "forecast_vol")
        if vol is not None:
            score -= max(0, (vol - 40) * 0.4)
            cite("forecast_vol", f"Forecast volatility {vol:.0f}% annualised")
        qty = _fact(pack, "suggested_qty")
        if qty is not None and qty <= 0:
            score = 15
            cite("suggested_qty", "Position size rounds to zero at the current risk budget")
        ic = _fact(pack, "impact_cost")
        if ic is not None and ic > 0.3:
            score -= 12
            cite("impact_cost", f"Impact cost of {ic:.2f}% will eat into the edge")

    blocked = next((f for f in pack.facts if f.metric == "surveillance_block"), None)
    if blocked:
        score = min(score, 20)
        points.append(Claim(claim=f"Surveillance restriction: {blocked.value}", cites=[blocked.id]))

    return AgentVerdict(
        agent=agent,
        symbol=pack.symbol,
        score=max(0.0, min(100.0, score)),
        confidence=0.55 if points else 0.3,
        stance="bullish" if score >= 60 else "bearish" if score <= 42 else "neutral",
        key_points=points[:4],
        abstain=not points,
        source="algo",
    )


# ------------------------------------------------------------------ llm path


async def run_analyst(agent: str, pack: EvidencePack) -> tuple[AgentVerdict, ValidationReport]:
    """One analyst on one symbol. Never raises — a failure becomes an algo verdict.

    The score is always `algo_verdict`'s, LLM on or off. The model contributes
    stance, cited reasoning, risks and its own confidence — judgement and prose
    — never the number itself. That number feeds `conviction` in `chief.fuse`
    and from there the BUY/ACCUMULATE/WATCH/AVOID action, which is exactly the
    kind of number this project's own rule reserves for `algo/`: "no model
    scores a stock, orders a list, or invents a ticker." A model asked for a
    0-100 score will produce one whether or not the case supports it, and nothing
    downstream can tell a calibrated number from a plausible-sounding one.
    """
    baseline = algo_verdict(agent, pack)
    llm = get_llm()
    if not llm.enabled:
        return baseline, ValidationReport()

    try:
        data, latency = await llm.complete_json(
            system=analyst_system(agent),
            user=render_for_prompt(pack),
            model=settings.analyst_model,
            max_tokens=900,
        )
        verdict = AgentVerdict(
            agent=agent,
            symbol=pack.symbol,
            score=baseline.score,
            # The algorithm's, not the model's: a self-reported confidence was a weight
            # inside conviction, so an unmeasured model number could reorder the list.
            confidence=baseline.confidence,
            stance=data.get("stance", "neutral"),
            key_points=[
                Claim(claim=str(p.get("claim", "")), cites=list(p.get("cites", [])))
                for p in data.get("key_points", [])
                if isinstance(p, dict)
            ],
            risks=[str(r) for r in data.get("risks", [])][:4],
            # Abstain means "no prose", not "no analyst": a cautious model used to delete
            # a stock by abstaining (fewer than 3 active analysts -> WATCH, conviction 0).
            abstain=baseline.abstain,
            source="llm",
            latency_ms=latency,
        )
        verdict, report = validate(verdict, pack)
        if report.rejected:
            log.warning(
                "validator rejected %d claim(s) from %s/%s: %s",
                len(report.rejected), agent, pack.symbol, report.reasons,
            )
        return verdict, report

    except (LLMUnavailable, ValueError, KeyError) as exc:
        log.info("analyst %s falling back to algo for %s: %s", agent, pack.symbol, exc)
        return baseline, ValidationReport()

"""Evidence Pack builder (spec section 7).

An agent never receives raw candles, article bodies or statements. It receives a
small set of pre-computed Facts, each with an id, and may only make claims that
cite those ids. That single constraint is what buys us both the latency and the
absence of invented numbers.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta
from typing import Any

from alphadesk.domain.types import (
    EvidencePack,
    Fact,
    FactorScores,
    IndicatorSet,
    MemoryItem,
    Pattern,
    Regime,
    RiskProfile,
    ScripStatus,
)

log = logging.getLogger(__name__)

SRC_IND = "technical.get_indicators"
SRC_PAT = "technical.detect_patterns"
SRC_ALG = "algo.rank"
SRC_RISK = "risk.position_size"
SRC_FUND = "fundamentals.get_ratios"
SRC_MKT = "market-data.get_scrip_status"

# ===========================================================================
# AG-7 / AG-9: evidence pack integrity
#
# Pure, deterministic arithmetic over an EvidencePack - belongs here, not in
# agents/contracts.py, which re-exports these so other agent code still reads
# the whole contract surface from one place.
# ===========================================================================

EVIDENCE_SCHEMA_VERSION = "2.0"
MAX_FACTS_PER_PACK = 40
DEFAULT_FACT_MAX_AGE = timedelta(days=2)

# Lower number wins when the pack has to be trimmed.
FACT_PRIORITY = {
    "surveillance_block": 0, "risk_warning": 0,
    "close": 1, "entry": 1, "stop_loss": 1, "target1": 1, "risk_reward": 1,
    "close_vs_ema200": 2, "rsi14": 2, "adx14": 2, "volume_ratio_20d": 2,
    "ml_probability": 2, "suggested_qty": 2,
    "pe": 3, "roce": 3, "debt_equity": 3, "rev_growth_yoy": 3,
    "market_regime": 3, "impact_cost": 3,
}
DEFAULT_PRIORITY = 5


def fact_priority(metric: str) -> int:
    if metric in FACT_PRIORITY:
        return FACT_PRIORITY[metric]
    for prefix, rank in (("pattern:", 4), ("anomaly:", 3), ("news:", 4),
                         ("regime:", 4), ("trend_", 4)):
        if metric.startswith(prefix):
            return rank
    return DEFAULT_PRIORITY


def resolve_conflicting_facts(facts: list[Any]) -> tuple[list[Any], list[dict]]:
    """AG-7: two facts claiming the same metric is a data bug, not a choice.

    Keeps the most recent, and reports the conflict rather than silently
    preferring whichever happened to be built first.
    """
    by_metric: dict[str, Any] = {}
    conflicts: list[dict] = []

    for fact in facts:
        existing = by_metric.get(fact.metric)
        if existing is None:
            by_metric[fact.metric] = fact
            continue

        conflicts.append({
            "metric": fact.metric,
            "kept": {"id": fact.id, "value": fact.value, "as_of": str(fact.as_of)},
            "dropped": {"id": existing.id, "value": existing.value,
                        "as_of": str(existing.as_of)},
            "reason": "duplicate metric - kept the more recent value",
        })
        if fact.as_of >= existing.as_of:
            by_metric[fact.metric] = fact

    if conflicts:
        log.warning("resolved %d conflicting fact(s): %s",
                    len(conflicts), [c["metric"] for c in conflicts])

    kept = [f for f in facts if by_metric.get(f.metric) is f]
    return kept, conflicts


def drop_stale_facts(facts: list[Any], as_of: datetime,
                     max_age: timedelta = DEFAULT_FACT_MAX_AGE) -> tuple[list[Any], list[str]]:
    """AG-9: a fact old enough to be wrong must not be cited as current."""
    fresh, stale = [], []
    for fact in facts:
        age = as_of - fact.as_of
        if age > max_age:
            stale.append(f"{fact.metric} ({age.days}d old)")
        else:
            fresh.append(fact)
    return fresh, stale


def cap_facts(facts: list[Any], limit: int = MAX_FACTS_PER_PACK) -> tuple[list[Any], list[str]]:
    """Trim by priority, never silently.

    An unbounded pack reintroduces exactly the latency and cost problem the
    Evidence Pack was built to solve.
    """
    if len(facts) <= limit:
        return facts, []

    ranked = sorted(facts, key=lambda f: (fact_priority(f.metric), f.id))
    kept, dropped = ranked[:limit], ranked[limit:]
    return kept, [f.metric for f in dropped]


def evidence_hash(pack: Any) -> str:
    """AG-6/AG-9: the content hash that makes a decision replayable.

    Two runs producing the same hash saw exactly the same inputs, so any
    difference in their output came from the model, not the data.
    """
    payload = {
        "symbol": pack.symbol,
        "agent": pack.agent,
        "as_of": pack.as_of.isoformat(),
        "facts": sorted(
            [{"m": f.metric, "v": str(f.value), "s": f.src} for f in pack.facts],
            key=lambda item: item["m"],
        ),
        "memories": sorted([m.text for m in getattr(pack, "memories", [])]),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


class _Builder:
    def __init__(self, as_of: datetime) -> None:
        self.facts: list[Fact] = []
        self.as_of = as_of
        self._n = 0

    def add(self, metric: str, value: float | str, src: str, unit: str = "") -> None:
        self._n += 1
        if isinstance(value, float):
            value = round(value, 4)
        self.facts.append(
            Fact(id=f"f{self._n}", metric=metric, value=value, unit=unit, src=src, as_of=self.as_of)
        )


# Which facts each analyst is allowed to see. This is the permission matrix from
# spec 5.3.1 expressed at the data level: independence is enforced, not requested.
AGENT_FACTS: dict[str, set[str]] = {
    "technical": {"technical", "pattern", "algo", "market"},
    # "research" is the cited research dossier (AG-11): qualitative claims, so the
    # two analysts that reason about the business and its news - not the ones
    # reading price, macro or risk arithmetic.
    "fundamental": {"fundamental", "market", "algo", "research"},
    "news": {"news", "market", "research"},
    "macro": {"macro", "market", "technical_rs"},
    "risk": {"risk", "technical_vol", "market"},
}


def build(
    agent: str,
    ind: IndicatorSet,
    patterns: list[Pattern],
    factors: FactorScores | None,
    risk: RiskProfile | None,
    status: ScripStatus | None,
    regime: Regime,
    regime_detail: dict,
    sector: str,
    fundamentals: dict | None = None,
    news: list[dict] | None = None,
    memories: list[MemoryItem] | None = None,
    probability: float | None = None,
    anomalies: list | None = None,
    trend: dict | None = None,
    character: dict | None = None,
    drift: dict | None = None,
    leaders: dict | None = None,
    dossier_facts: list[Fact] | None = None,
) -> EvidencePack:
    b = _Builder(ind.ts)
    allowed = AGENT_FACTS.get(agent, set())
    fundamentals = fundamentals or {}
    news = news or []

    if "technical" in allowed:
        b.add("close", ind.close, SRC_IND, "INR")
        b.add("rsi14", ind.rsi14, SRC_IND)
        b.add("macd_hist", ind.macd_hist, SRC_IND)
        if ind.ema200 is not None:
            b.add("close_vs_ema200", (ind.close / ind.ema200 - 1) * 100, SRC_IND, "%")
        b.add("close_vs_ema50", (ind.close / ind.ema50 - 1) * 100, SRC_IND, "%")
        if ind.ema200 is not None:
            b.add("ema_stack_aligned", "yes" if ind.ema20 > ind.ema50 > ind.ema200 else "no", SRC_IND)
        b.add("adx14", ind.adx14, SRC_IND)
        b.add("volume_ratio_20d", ind.volume_ratio_20d, SRC_IND, "x")
        b.add("rel_strength_3m", ind.rel_strength, SRC_IND, "%")
        if ind.dist_from_52w_high is not None:
            b.add("dist_from_52w_high", ind.dist_from_52w_high, SRC_IND, "%")

    if "technical_rs" in allowed:
        b.add("rel_strength_3m", ind.rel_strength, SRC_IND, "%")
        if ind.ema200 is not None:
            b.add("close_vs_ema200", (ind.close / ind.ema200 - 1) * 100, SRC_IND, "%")

    if "technical_vol" in allowed:
        b.add("realised_vol", ind.realised_vol, SRC_IND, "%")
        b.add("atr_pct", ind.atr14 / ind.close * 100, SRC_IND, "%")

    if "technical" in allowed and trend:
        for tf in ("daily", "weekly", "monthly"):
            if tf in trend and "trend" in trend[tf]:
                b.add(f"trend_{tf}", str(trend[tf]["trend"]), SRC_PAT)
        b.add("timeframes_aligned", "yes" if trend.get("aligned") else "no", SRC_PAT)

    # Whether this name trends or reverts, and how liquid it is. The technical
    # analyst needs the first to know whether a momentum reading means anything
    # here; the risk analyst needs the second to know whether the position can
    # be exited at the quoted price.
    # Post-earnings drift. Prices under-react to surprises and keep moving for
    # roughly a quarter, so a stock two weeks past a large beat is in a
    # different state from the same chart with no results behind it.
    if drift and drift.get("in_drift_window") and drift.get("sue") is not None:
        for scope in ("technical", "fundamental", "news"):
            if scope in allowed:
                b.add("earnings_surprise_sue", f"{drift['sue']:+.2f}", SRC_ALG)
                b.add("days_since_results", str(drift["days_since_results"]), SRC_ALG)
                b.add("drift_direction", str(drift["direction"]), SRC_ALG)
                break

    # Cross-stock momentum: another name repriced first and this one has not
    # caught up yet. Only ever present when the link survived correction.
    if leaders and leaders.get("has_leaders") and "technical" in allowed:
        for entry in leaders["leaders"][:2]:
            b.add(
                f"led_by_{entry['symbol']}",
                f"lag {entry['lag']}d, r={entry['correlation']:+.2f}",
                SRC_ALG,
            )

    if character:
        if "technical" in allowed:
            b.add("trend_character", str(character.get("character", "unknown")), SRC_ALG)
            if character.get("half_life_days") is not None:
                b.add(
                    "mean_reversion_half_life_days",
                    f"{character['half_life_days']:.0f}", SRC_ALG,
                )
            break_info = character.get("break") or {}
            if break_info.get("detected"):
                b.add(
                    "regime_break",
                    f"{break_info.get('direction', 'unknown')} break "
                    f"{break_info.get('bars_since', '?')} bars ago",
                    SRC_ALG,
                )
        if "risk" in allowed and character.get("illiquidity_percentile") is not None:
            b.add(
                "illiquidity_percentile",
                f"{character['illiquidity_percentile']:.0%}", SRC_ALG,
            )

    if "technical" in allowed and anomalies:
        for a in anomalies[:3]:
            b.add(f"anomaly:{a.kind}", f"{a.severity} (z {a.zscore:+.1f})", SRC_PAT)

    if "pattern" in allowed:
        for p in patterns[:4]:
            b.add(f"pattern:{p.name}", f"{p.direction} @ conf {p.confidence:.2f}", SRC_PAT)
        if not patterns:
            b.add("pattern", "none detected", SRC_PAT)

    if "fundamental" in allowed and fundamentals:
        for key, unit in (
            ("pe", "x"),
            ("pb", "x"),
            ("roce", "%"),
            ("debt_equity", "x"),
            ("rev_growth_yoy", "%"),
            ("profit_growth_yoy", "%"),
            ("promoter_pledge", "%"),
        ):
            # `key in fundamentals` is not "this was measured" - the real
            # adapter always carries the key, with an explicit `None` value
            # when Yahoo does not report it (roce, always; the rest, often).
            # `float(fundamentals[key])` on that crashed the whole cycle. A
            # fact nobody measured does not belong in the pack at all: the
            # agent should see nothing about it, not a fabricated number.
            value = fundamentals.get(key)
            if value is not None:
                b.add(key, float(value), SRC_FUND, unit)
        sector_pe = fundamentals.get("sector_pe")
        if sector_pe is not None:
            b.add("sector_median_pe", float(sector_pe), SRC_FUND, "x")

    if "news" in allowed:
        for item in news[:5]:
            sentiment = item.get("sentiment")
            materiality = item.get("materiality")
            sentiment_text = f"{sentiment:+.2f}" if sentiment is not None else "unmeasured"
            materiality_text = str(materiality) if materiality is not None else "unmeasured"
            b.add(
                f"news:{item.get('headline', '')[:70]}",
                f"sentiment {sentiment_text}, materiality {materiality_text}",
                "news.get_news",
            )
        if not news:
            b.add("news", "no material items in window", "news.get_news")

    if "macro" in allowed:
        b.add("market_regime", regime.value, "algo.get_regime")
        for k, v in regime_detail.items():
            b.add(f"regime:{k}", v if isinstance(v, (int, float)) else str(v), "algo.get_regime")
        b.add("sector", sector, SRC_MKT)

    if "risk" in allowed and risk is not None:
        b.add("entry", risk.entry, SRC_RISK, "INR")
        b.add("stop_loss", risk.stop_loss, SRC_RISK, "INR")
        b.add("target1", risk.target1, SRC_RISK, "INR")
        b.add("risk_reward", risk.risk_reward, SRC_RISK, "x")
        b.add("forecast_vol", risk.forecast_vol, SRC_RISK, "%")
        b.add("suggested_qty", float(risk.suggested_qty), SRC_RISK, "shares")
        for w in risk.warnings[:3]:
            b.add("risk_warning", w, SRC_RISK)

    if "market" in allowed and status is not None:
        b.add("impact_cost", status.impact_cost, SRC_MKT, "%")
        b.add("avg_turnover_20d", status.avg_turnover_20d, SRC_MKT, "INR")
        blocked, why = status.blocked
        if blocked:
            b.add("surveillance_block", why or "blocked", SRC_MKT)
        else:
            # "Not blocked" and "nobody could check" are different claims, and
            # only one of them is reassuring. A feed without NSE circulars
            # clears every name it knows nothing about, so the gap is stated as
            # a fact the Chief can cite rather than left to look like a pass.
            checked, caveat = status.surveillance_checked
            if not checked:
                b.add("surveillance_unchecked", caveat or "not checked", SRC_MKT)

    if "algo" in allowed:
        if probability is not None:
            b.add("ml_probability", probability, SRC_ALG)
        if factors is not None:
            b.add("factor_composite", factors.composite, SRC_ALG)
            b.add("factor_momentum", factors.momentum, SRC_ALG)

    # AG-7: two facts claiming the same metric is a data bug, not a choice -
    # today's branches never overlap for one agent (e.g. no agent is granted
    # both "technical" and "technical_rs"), so this is a no-op in practice, but
    # a future AGENT_FACTS change that grants overlapping categories must not
    # silently hand an agent two contradictory values for one metric.
    deduped_facts, conflicts = resolve_conflicting_facts(b.facts)
    if conflicts:
        log.warning("%s/%s: %d conflicting fact(s) resolved: %s",
                    agent, ind.symbol, len(conflicts), conflicts)

    # AG-11: appended *after* conflict resolution on purpose - several cited claims
    # legitimately share one metric ("research:bull_case"), and that pass treats a
    # repeated metric as a data bug and keeps one. They carry their own d* ids.
    if dossier_facts and "research" in allowed:
        deduped_facts = deduped_facts + list(dossier_facts)

    # AG-9: an unbounded pack reintroduces exactly the latency/cost problem the
    # Evidence Pack was built to solve. `cap_facts` existed, tested, with no
    # caller - a technical agent with patterns, anomalies, leaders, drift and
    # character facts all present at once can plausibly clear this limit.
    kept_facts, dropped = cap_facts(deduped_facts)
    if dropped:
        log.info("%s/%s: capped evidence pack, dropped %d lowest-priority fact(s): %s",
                 agent, ind.symbol, len(dropped), dropped)

    return EvidencePack(
        symbol=ind.symbol,
        agent=agent,
        as_of=ind.ts,
        regime=regime,
        sector=sector,
        facts=kept_facts,
        memories=memories or [],
    )


def render_for_prompt(pack: EvidencePack) -> str:
    """Compact text rendering — this is literally what the model sees."""
    lines = [f"SYMBOL: {pack.symbol}  SECTOR: {pack.sector}  REGIME: {pack.regime.value}", "FACTS:"]
    for f in pack.facts:
        unit = f" {f.unit}" if f.unit else ""
        lines.append(f"  [{f.id}] {f.metric} = {f.value}{unit}")
    if pack.memories:
        lines.append("PRIOR EXPERIENCE (cite like facts):")
        for m in pack.memories:
            lines.append(f"  [{m.id}] ({m.type}, conf {m.confidence:.2f}) {m.text}")
    return "\n".join(lines)

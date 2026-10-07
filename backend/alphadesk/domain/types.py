"""Typed contracts shared across every layer.

The important ones are Fact / EvidencePack / AgentVerdict: they encode the
anti-hallucination contract from spec section 7. An agent receives Facts and may
only make claims that cite Fact ids.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- market


class Candle(BaseModel):
    symbol: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class Quote(BaseModel):
    symbol: str
    ltp: float
    change_pct: float
    volume: int
    ts: datetime


class Regime(StrEnum):
    RISK_ON = "risk_on"
    NEUTRAL = "neutral"
    RISK_OFF = "risk_off"


class MarketStatus(StrEnum):
    PRE_OPEN = "pre_open"
    OPEN = "open"
    CLOSED = "closed"
    HOLIDAY = "holiday"


class ScripStatus(BaseModel):
    """NSE surveillance state. Drives hard vetoes — see spec section 0.1."""

    symbol: str
    circuit_band: float = 20.0
    asm_stage: str | None = None
    gsm_stage: str | None = None
    fno_ban: bool = False
    at_circuit: bool = False
    avg_turnover_20d: float = 0.0
    impact_cost: float = 0.05
    #: Whether the feed can actually answer the ASM/GSM/ban questions.
    #:
    #: `asm_stage`, `gsm_stage` and `fno_ban` cannot express "unknown" - a bool
    #: has no third state and `None` on a stage reads as "not under ASM". A feed
    #: without NSE circulars (Yahoo, for one) would therefore clear every name
    #: it knows nothing about, which is a hard veto silently disarmed.
    surveillance_known: bool = True

    @property
    def blocked(self) -> tuple[bool, str | None]:
        if self.at_circuit:
            return True, "at circuit — not reliably fillable"
        if self.asm_stage:
            return True, f"under ASM {self.asm_stage}"
        if self.gsm_stage:
            return True, f"under GSM {self.gsm_stage}"
        if self.fno_ban:
            return True, "in F&O ban period"
        return False, None

    @property
    def surveillance_checked(self) -> tuple[bool, str | None]:
        """Was the surveillance veto actually able to run?

        Separate from `blocked` on purpose. `blocked` answers "is this name
        barred"; this answers "did anyone look". A caller that treats a
        no-answer as a pass is making the same mistake as reading `0.0` for a
        missing measurement, and callers should surface the caveat rather than
        drop the name.
        """
        if self.surveillance_known:
            return True, None
        return False, (
            "surveillance status unavailable from this feed — ASM, GSM and F&O "
            "ban were not checked"
        )


# --------------------------------------------------------------------------- analytics


class IndicatorSet(BaseModel):
    symbol: str
    ts: datetime
    close: float
    rsi14: float
    macd: float
    macd_signal: float
    macd_hist: float
    ema20: float
    ema50: float
    # None when there are under 200 bars: an average of fewer bars is not the 200-day average and
    # is never presented as one (H12).
    ema200: float | None
    atr14: float
    adx14: float
    bb_upper: float
    bb_lower: float
    vwap: float
    volume_ratio_20d: float
    rel_strength: float
    dist_from_52w_high: float | None       # None under 252 bars: a high over less than a year is not a 52-week high
    realised_vol: float


class Pattern(BaseModel):
    name: str
    direction: Literal["bullish", "bearish"]
    confidence: float
    level: float | None = None


class FactorScores(BaseModel):
    symbol: str
    momentum: float = 0.0
    quality: float = 0.0
    value: float = 0.0
    low_vol: float = 0.0
    growth: float = 0.0
    composite: float = 0.0


class RiskProfile(BaseModel):
    symbol: str
    entry: float
    stop_loss: float
    target1: float
    target2: float
    risk_reward: float
    atr_pct: float
    forecast_vol: float
    suggested_qty: int
    capital_at_risk: float
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- evidence contract


class Fact(BaseModel):
    """One verified number or label. The only thing an LLM is ever shown."""

    id: str
    metric: str
    value: float | str
    unit: str = ""
    src: str
    as_of: datetime


class MemoryItem(BaseModel):
    id: str
    type: Literal["episodic", "semantic", "procedural", "user"]
    text: str
    confidence: float
    # Provenance, the way Fact.src/as_of already work (GAPS AG-10): where this
    # belief came from and when it was last confirmed. Without it a memory
    # injected into a prompt is indistinguishable from an assertion.
    src: str = ""
    as_of: datetime | None = None


class EvidencePack(BaseModel):
    symbol: str
    agent: str
    as_of: datetime
    regime: Regime
    sector: str
    facts: list[Fact]
    memories: list[MemoryItem] = Field(default_factory=list)
    token_budget: int = 1500

    def fact_index(self) -> dict[str, Fact]:
        return {f.id: f for f in self.facts}

    def valid_ids(self) -> set[str]:
        return {f.id for f in self.facts} | {m.id for m in self.memories}


class Claim(BaseModel):
    claim: str
    cites: list[str] = Field(default_factory=list)


class AgentVerdict(BaseModel):
    agent: str
    symbol: str
    agent_version: str = "1.0.0"
    score: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)
    stance: Literal["bullish", "neutral", "bearish"] = "neutral"
    key_points: list[Claim] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    abstain: bool = False
    source: Literal["llm", "algo"] = "algo"
    latency_ms: int = 0
    rejected_claims: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- output


class Action(StrEnum):
    BUY = "BUY"
    ACCUMULATE = "ACCUMULATE"
    WATCH = "WATCH"
    AVOID = "AVOID"
    # R-5: "we could not form a view" is a different statement from "we looked
    # and decided to wait". Collapsing the two lets a data outage read as a
    # considered opinion.
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class Recommendation(BaseModel):
    symbol: str
    name: str
    sector: str
    rank: int
    action: Action
    conviction: float
    dispersion: float
    ml_probability: float
    entry_low: float
    entry_high: float
    stop_loss: float
    target1: float
    target2: float
    risk_reward: float
    suggested_qty: int
    horizon: str
    thesis: str
    invalidation: str
    patterns: list[Pattern] = Field(default_factory=list)
    agent_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    # Model inputs at decision time (None = not measured). What an outcome is
    # later trained on; see GAPS C7.
    features: dict[str, float | None] | None = None
    veto_reason: str | None = None
    critic_concerns: list[str] = Field(default_factory=list)
    critic_penalty: float = 0.0
    cost_adjusted_target_pct: float = 0.0
    generated_by: Literal["llm", "algo"] = "algo"
    # What the publication gate concluded, carried through to the UI so the
    # reader sees which control fired rather than an unexplained downgrade.
    blocked_by: str | None = None
    action_definition: dict[str, str] = Field(default_factory=dict)
    market_note: str | None = None
    data_completeness: float = 1.0
    # Share of capital this name holds in the book, after HRP and
    # volatility targeting. `suggested_qty` is derived from it.
    portfolio_weight: float | None = None


class CycleResult(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime
    # None when market data was unavailable: a regime nobody measured is not
    # reported as NEUTRAL (GAPS R-5).
    regime: Regime | None
    universe_size: int
    screened: int
    ranked: int
    picks: list[Recommendation]
    degraded: bool = False
    degraded_reason: str | None = None
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    agent_stats: dict[str, Any] = Field(default_factory=dict)
    # Candidates the publication gate refused, with the reason. A cycle that
    # publishes three picks instead of ten should say why, not just look thin.
    withheld: list[dict[str, Any]] = Field(default_factory=list)
    kill_switch: dict[str, Any] = Field(default_factory=dict)
    # How the picks were sized as one book: weights, scaling and diagnostics.
    allocation: dict[str, Any] = Field(default_factory=dict)
    # Every analyst decision with the evidence it saw (GAPS AG-6), persisted by
    # `Store.save_run`. Excluded from serialisation: it is an audit record, large,
    # and must not ride along in every API response.
    decision_audit: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    # Candidate mode only (P-9): every ranked name in the algorithm's order with its action
    # label, and the names that matched but failed a hard rule. Internal - excluded from
    # serialisation like the audit.
    ranked_queue: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    unranked: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    # Candidate mode with a profile: how the profile scored the set (method, dropped features...).
    profile_trace: dict[str, Any] = Field(default_factory=dict, exclude=True)


# --------------------------------------------------------------------------- portfolio


class Verdict(StrEnum):
    ADD = "ADD"
    HOLD = "HOLD"
    TRIM = "TRIM"
    EXIT = "EXIT"


class Position(BaseModel):
    id: str
    # Who owns it. Optional only so the paper book the desk keeps for its own
    # track record (FR-508) can be unowned; a real holding always has one.
    user_id: str | None = None
    symbol: str
    qty: float
    avg_price: float
    opened_at: datetime
    stop_loss: float | None = None
    target: float | None = None
    paper: bool = False
    last_ca_applied: str | None = None      # DI-3 idempotency guard


class CorporateAction(BaseModel):
    """`adjustment_factor` is the PRICE multiplier: a 1:1 bonus is 0.5."""

    id: str
    symbol: str
    ex_date: datetime
    action_type: Literal["bonus", "split", "rights", "dividend"]
    ratio_num: float = 1.0
    ratio_den: float = 1.0
    amount: float = 0.0

    @property
    def adjustment_factor(self) -> float:
        if self.action_type in ("bonus", "split"):
            # bonus 1:1 -> holder ends with 2 shares for every 1 -> price x 0.5
            total = self.ratio_num + self.ratio_den if self.action_type == "bonus" else self.ratio_num
            base = self.ratio_den
            return base / total if total else 1.0
        return 1.0


class PersistenceView(BaseModel):
    """Whether a fall is a dip or a decline.

    A price below its stop is a fact; whether it comes back is a question, and
    these three answer it from different angles. `character` says whether the
    name reverts at all, `half_life` how fast, `broke_down` whether the level
    genuinely shifted rather than wobbled.
    """

    character: str                      # trending | mean_reverting | random_walk | unknown
    half_life: float | None = None      # days; None when the fit is not reverting
    broke_down: bool = False            # level shifted down and has not recovered
    bars_since_break: int | None = None
    recovered: bool = False             # price is back at the pre-break level
    drawdown_from_baseline: float | None = None   # %, None when not measured
    adjustment: str | None = None       # "softened" | "escalated" | None
    note: str | None = None


class PositionHealth(BaseModel):
    position_id: str
    user_id: str | None = None
    symbol: str
    ltp: float
    qty: float
    avg_price: float
    invested: float
    current_value: float
    pnl_abs: float
    pnl_pct: float
    net_pnl_after_costs: float
    health_score: float
    verdict: Verdict
    reason: str
    drivers: dict[str, float]
    days_held: int
    # How the verdict was adjusted by the persistence gate, and why. `None`
    # means the gate did not run (no price history supplied) - which is not the
    # same as "the gate ran and found nothing", so it is not an empty string.
    persistence: PersistenceView | None = None


class PortfolioRisk(BaseModel):
    total_invested: float
    current_value: float
    pnl_abs: float
    pnl_pct: float
    # None means "cannot be computed" (insufficient overlapping history) -
    # never conflate with 0.0, which would read as "measured, and riskless".
    var_95: float | None
    cvar_95: float | None
    beta: float | None
    max_drawdown: float | None
    concentration: dict[str, float]
    top_correlations: list[dict[str, Any]]
    warnings: list[str]


class Notification(BaseModel):
    id: str
    # Who it is for. None means desk-wide (a market-regime change), which every
    # authenticated user may see; anything derived from a holding must name its
    # recipient or it leaks that holding.
    user_id: str | None = None
    symbol: str | None
    trigger_type: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    title: str
    body: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    read: bool = False

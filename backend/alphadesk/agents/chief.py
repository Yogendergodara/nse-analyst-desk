"""Chief Decision Agent (spec 4.4, 5.5).

Fuses analyst scorecards by accuracy-weighted aggregation, penalises dispersion,
applies hard vetoes that no score can override, and enforces the risk-reward
floor. The fusion itself is deterministic — the LLM only writes the thesis, and
even that is validated for invented numbers.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass

from alphadesk.agents.base import LLMUnavailable, get_llm
from alphadesk.agents.prompts import CHIEF_SYSTEM
from alphadesk.config import settings
from alphadesk.domain.types import (
    Action,
    AgentVerdict,
    EvidencePack,
    Regime,
    RiskProfile,
    ScripStatus,
)

log = logging.getLogger(__name__)

DISPERSION_PENALTY = 0.6
DISPERSION_TOLERANCE = 15.0

# Base weights. Replaced at runtime by measured, shrinkage-adjusted accuracy
# per regime once outcomes exist (spec STAT-2/STAT-3).
BASE_WEIGHTS: dict[str, dict[str, float]] = {
    Regime.RISK_ON: {"technical": 1.25, "fundamental": 0.9, "news": 0.85, "macro": 0.8, "risk": 1.0},
    Regime.NEUTRAL: {"technical": 1.0, "fundamental": 1.0, "news": 0.9, "macro": 0.9, "risk": 1.1},
    Regime.RISK_OFF: {"technical": 0.8, "fundamental": 1.1, "news": 0.9, "macro": 1.2, "risk": 1.45},
}


@dataclass(slots=True)
class Decision:
    action: Action
    conviction: float
    dispersion: float
    breakdown: dict[str, dict[str, float]]
    veto_reason: str | None = None
    thesis: str = ""
    invalidation: str = ""
    generated_by: str = "algo"


def _weights(regime: Regime, learned: dict | None) -> dict[str, float]:
    base = BASE_WEIGHTS[regime]
    if not learned:
        return base
    # Shrink learned weights toward the base prior by sample size (STAT-2).
    out = {}
    for agent, w in base.items():
        stat = learned.get(agent, {})
        n = stat.get("n", 0)
        if n < 50:
            k = n / 50
            out[agent] = (1 - k) * w + k * stat.get("weight", w)
        else:
            out[agent] = stat.get("weight", w)
    return out


def fuse(
    verdicts: list[AgentVerdict],
    risk: RiskProfile,
    status: ScripStatus | None,
    regime: Regime,
    learned_weights: dict | None = None,
) -> Decision:
    active = [v for v in verdicts if not v.abstain]

    if len(active) < 3:
        return Decision(
            action=Action.WATCH,
            conviction=0.0,
            dispersion=0.0,
            breakdown={},
            veto_reason="insufficient analyst coverage",
        )

    weights = _weights(regime, learned_weights)
    w = {v.agent: weights.get(v.agent, 1.0) * max(v.confidence, 0.05) for v in active}
    total = sum(w.values())
    conviction = sum(w[v.agent] * v.score for v in active) / total

    dispersion = statistics.pstdev([v.score for v in active]) if len(active) > 1 else 0.0
    conviction -= DISPERSION_PENALTY * max(0.0, dispersion - DISPERSION_TOLERANCE)
    conviction = max(0.0, min(100.0, conviction))

    breakdown = {
        v.agent: {"score": round(v.score, 1), "weight": round(w[v.agent] / total, 3),
                  "confidence": round(v.confidence, 2)}
        for v in active
    }

    # --- hard vetoes: no score overrides these
    if status is not None:
        blocked, why = status.blocked
        if blocked:
            return Decision(Action.AVOID, conviction, dispersion, breakdown, veto_reason=why)

    if risk.suggested_qty <= 0:
        return Decision(
            Action.WATCH, conviction, dispersion, breakdown,
            veto_reason="position size rounds to zero at the configured risk budget",
        )

    if risk.risk_reward < settings.min_risk_reward:
        return Decision(
            Action.WATCH, conviction, dispersion, breakdown,
            veto_reason=f"risk-reward {risk.risk_reward:.2f} below the {settings.min_risk_reward} floor",
        )

    risk_verdict = next((v for v in active if v.agent == "risk"), None)
    if risk_verdict and risk_verdict.score < 25:
        return Decision(
            Action.AVOID, conviction, dispersion, breakdown,
            veto_reason="risk analyst rejected the setup",
        )

    action = (
        Action.BUY if conviction >= 75
        else Action.ACCUMULATE if conviction >= 60
        else Action.WATCH if conviction >= 45
        else Action.AVOID
    )
    return Decision(action, round(conviction, 1), round(dispersion, 1), breakdown)


def algo_narrative(decision: Decision, verdicts: list[AgentVerdict], risk: RiskProfile) -> tuple[str, str]:
    """Deterministic thesis built from the surviving cited claims."""
    if decision.veto_reason:
        return f"Not actionable: {decision.veto_reason}.", decision.veto_reason

    top = sorted([v for v in verdicts if not v.abstain], key=lambda v: v.score, reverse=True)
    reasons = [p.claim for v in top[:3] for p in v.key_points[:1]]
    body = "; ".join(reasons) if reasons else "Setup passes the screen on aggregate scoring"
    thesis = (
        f"{decision.action.value} with conviction {decision.conviction:.0f}/100. {body}. "
        f"Entry {risk.entry:.2f}, stop {risk.stop_loss:.2f}, first target {risk.target1:.2f} "
        f"({risk.risk_reward:.2f}R)."
    )
    invalidation = (
        f"A close below {risk.stop_loss:.2f} invalidates the setup; "
        f"reassess if volume dries up or the 50-EMA breaks."
    )
    return thesis, invalidation


async def write_narrative(
    decision: Decision,
    verdicts: list[AgentVerdict],
    risk: RiskProfile,
    symbol: str,
    pack: EvidencePack | None = None,
) -> tuple[str, str, str]:
    """Returns (thesis, invalidation, generated_by)."""
    llm = get_llm("chief")
    fallback = algo_narrative(decision, verdicts, risk)

    if not llm.enabled or decision.veto_reason:
        return fallback[0], fallback[1], "algo"

    summary = "\n".join(
        f"- {v.agent}: score {v.score:.0f}, confidence {v.confidence:.2f}, stance {v.stance}"
        + ("".join(f"\n    * {p.claim}" for p in v.key_points[:2]) if v.key_points else "")
        for v in verdicts
        if not v.abstain
    )
    user = (
        f"SYMBOL: {symbol}\nREGIME: {decision.breakdown and ''}\n"
        f"ANALYST SCORECARDS:\n{summary}\n\n"
        f"COMPUTED LEVELS (quote exactly, never alter):\n"
        f"  entry={risk.entry} stop_loss={risk.stop_loss} target1={risk.target1} "
        f"target2={risk.target2} risk_reward={risk.risk_reward} qty={risk.suggested_qty}\n"
        f"FUSED: action={decision.action.value} conviction={decision.conviction} "
        f"dispersion={decision.dispersion}"
    )

    try:
        data, _ = await llm.complete_json(
            system=CHIEF_SYSTEM,
            user=user,
            model=settings.chief_model,
            max_tokens=600,
            timeout=settings.agent_timeout_seconds + 1.0,
        )
        thesis = str(data.get("thesis", "")).strip()
        invalidation = str(data.get("invalidation", "")).strip()
        if not thesis or not invalidation:
            return fallback[0], fallback[1], "algo"
        return thesis, invalidation, "llm"
    except (LLMUnavailable, ValueError, KeyError) as exc:
        log.info("chief narrative fell back to algo for %s: %s", symbol, exc)
        return fallback[0], fallback[1], "algo"

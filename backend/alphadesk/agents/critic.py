"""Critic pass (spec FR-312).

Adversarially challenges the top picks before publication: "what would make this
wrong?" It may **demote, never promote** — an asymmetry that matters, because a
critic that can raise conviction becomes a second, unaccountable analyst.

Runs deterministically when the LLM is unavailable, so the challenge always
happens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from alphadesk.agents.base import LLMUnavailable, get_llm
from alphadesk.agents.contracts import register_prompt
from alphadesk.config import settings
from alphadesk.domain.types import AgentVerdict, IndicatorSet, RiskProfile, ScripStatus

log = logging.getLogger(__name__)

CRITIC_SYSTEM = """You are the risk critic on an equity desk. Your only job is to
find the strongest case AGAINST a proposed trade.

You are given the analyst scorecards and the computed levels. You may not
introduce new numbers - quote only what you were given, or speak qualitatively.

Judge:
1. Is the evidence actually strong, or does it just look strong?
2. Are the analysts agreeing for the same reason (correlated, not independent)?
3. What is the most likely way this loses money in the next few weeks?
4. Is anything conspicuously missing from the evidence?

Return ONE JSON object:
{"concerns": ["<specific concern>"], "severity": "none"|"minor"|"serious",
 "penalty": 0-25, "would_pass": true|false}

`penalty` is how many conviction points to remove. Be strict but proportionate:
reserve serious/20+ for a genuine flaw, not for ordinary uncertainty."""

register_prompt("critic", CRITIC_SYSTEM)     # AG-3


@dataclass
class Critique:
    concerns: list[str] = field(default_factory=list)
    severity: str = "none"
    penalty: float = 0.0
    source: str = "algo"

    @property
    def blocks(self) -> bool:
        return self.severity == "serious"


def algo_critique(
    verdicts: list[AgentVerdict],
    risk: RiskProfile,
    ind: IndicatorSet,
    status: ScripStatus | None,
    dispersion: float,
) -> Critique:
    """Deterministic adversarial checks. Always runs, LLM or not."""
    concerns: list[str] = []
    penalty = 0.0

    active = [v for v in verdicts if not v.abstain]

    # 1. thin evidence dressed as conviction
    thin = [v for v in active if not v.key_points]
    if len(thin) >= 2:
        concerns.append(
            f"{len(thin)} analysts scored without citing any evidence - conviction is thinner "
            "than the number suggests"
        )
        penalty += 8

    # 2. agreement that is really one opinion counted several times
    if active and dispersion < 4 and len(active) >= 4:
        concerns.append(
            "analysts agree almost exactly, which usually means they are reading the same "
            "signal rather than confirming each other independently"
        )
        penalty += 5

    # 3. the trade needs an unusually large move to clear costs
    move_needed = (risk.target1 - risk.entry) / risk.entry * 100
    if move_needed > 25:
        concerns.append(
            f"target implies a {move_needed:.0f}% move - large enough that the stop will "
            "probably be hit first"
        )
        penalty += 10

    # 4. buying strength after it has already been paid for
    if ind.rsi14 > 75 and ind.dist_from_52w_high is not None and ind.dist_from_52w_high > -2:
        concerns.append(
            f"RSI {ind.rsi14:.0f} at the highs - entering after the move, with a poor "
            "risk-adjusted entry"
        )
        penalty += 12

    # 5. volatility that makes the stop a coin flip
    if risk.forecast_vol > 55:
        concerns.append(
            f"forecast volatility {risk.forecast_vol:.0f}% - normal noise can take out the stop"
        )
        penalty += 10

    # 6. liquidity that quietly eats the edge
    if status and status.impact_cost > 0.25:
        concerns.append(
            f"impact cost {status.impact_cost:.2f}% will consume a meaningful part of the edge"
        )
        penalty += 8

    # 7. one loud analyst carrying the whole thesis
    if active:
        top = max(active, key=lambda v: v.score)
        others = [v.score for v in active if v.agent != top.agent]
        if others and top.score - (sum(others) / len(others)) > 30:
            concerns.append(
                f"the case rests almost entirely on the {top.agent} analyst; the rest are "
                "materially less positive"
            )
            penalty += 10

    penalty = min(penalty, 25.0)
    severity = "serious" if penalty >= 20 else "minor" if penalty >= 8 else "none"
    return Critique(concerns=concerns, severity=severity, penalty=penalty, source="algo")


async def critique(
    symbol: str,
    verdicts: list[AgentVerdict],
    risk: RiskProfile,
    ind: IndicatorSet,
    status: ScripStatus | None,
    dispersion: float,
) -> Critique:
    """Deterministic critique always runs; the LLM can only add to the penalty."""
    base = algo_critique(verdicts, risk, ind, status, dispersion)

    llm = get_llm("chief")
    if not llm.enabled:
        return base

    summary = "\n".join(
        f"- {v.agent}: score {v.score:.0f} conf {v.confidence:.2f} stance {v.stance}"
        + "".join(f"\n    * {p.claim}" for p in v.key_points[:2])
        for v in verdicts
        if not v.abstain
    )
    user = (
        f"SYMBOL: {symbol}\nANALYSTS:\n{summary}\n\n"
        f"LEVELS: entry={risk.entry} stop={risk.stop_loss} target1={risk.target1} "
        f"rr={risk.risk_reward} forecast_vol={risk.forecast_vol}\n"
        f"DISPERSION: {dispersion:.1f}\n"
        f"DETERMINISTIC CONCERNS ALREADY RAISED: {base.concerns or 'none'}"
    )

    try:
        data, _ = await llm.complete_json(
            system=CRITIC_SYSTEM, user=user, model=settings.chief_model, max_tokens=500,
            timeout=settings.agent_timeout_seconds,
        )
        llm_penalty = float(max(0.0, min(25.0, data.get("penalty", 0))))
        concerns = base.concerns + [str(c) for c in data.get("concerns", [])][:3]
        # The critic can only ever remove conviction, never add it.
        penalty = min(25.0, max(base.penalty, llm_penalty))
        severity = "serious" if penalty >= 20 else "minor" if penalty >= 8 else "none"
        return Critique(concerns=concerns, severity=severity, penalty=penalty, source="llm")
    except (LLMUnavailable, ValueError, KeyError) as exc:
        log.info("critic fell back to algo for %s: %s", symbol, exc)
        return base

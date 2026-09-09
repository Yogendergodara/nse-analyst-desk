"""Output validator (spec FR-704a) — the hallucination gate.

Runs deterministically after every LLM response:

  1. every claim must cite at least one id from the pack it was given
  2. every cited id must exist
  3. every number appearing in a claim must match a fact value within tolerance

Anything that fails is stripped and counted. Hallucination stops being a hope
and becomes a metric on a dashboard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from alphadesk.domain.types import AgentVerdict, EvidencePack

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
TOLERANCE = 0.02  # 2% — allows honest rounding in prose, not invented figures

# Numbers that are ordinary English rather than claims about data.
_BENIGN = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 20.0, 26.0, 50.0, 100.0, 200.0, 52.0}


@dataclass(slots=True)
class ValidationReport:
    accepted: int = 0
    rejected: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def rejection_rate(self) -> float:
        total = self.accepted + len(self.rejected)
        return len(self.rejected) / total if total else 0.0


def _numeric_facts(pack: EvidencePack) -> list[float]:
    out: list[float] = []
    for f in pack.facts:
        if isinstance(f.value, (int, float)):
            out.append(float(f.value))
        else:
            out.extend(float(m) for m in NUMBER_RE.findall(str(f.value)))
    return out


def _number_supported(value: float, facts: list[float]) -> bool:
    if value in _BENIGN:
        return True
    for fv in facts:
        if abs(fv) < 1e-9:
            if abs(value) < 1e-9:
                return True
            continue
        if abs(value - fv) / abs(fv) <= TOLERANCE:
            return True
    return False


def validate(verdict: AgentVerdict, pack: EvidencePack) -> tuple[AgentVerdict, ValidationReport]:
    report = ValidationReport()
    valid_ids = pack.valid_ids()
    facts = _numeric_facts(pack)
    kept = []

    for claim in verdict.key_points:
        text = claim.claim

        if not claim.cites:
            report.rejected.append(text)
            report.reasons.append("uncited claim")
            continue

        unknown = [c for c in claim.cites if c not in valid_ids]
        if unknown:
            report.rejected.append(text)
            report.reasons.append(f"unknown fact id(s): {', '.join(unknown)}")
            continue

        bad = [
            n
            for n in (float(m) for m in NUMBER_RE.findall(text))
            if not _number_supported(n, facts)
        ]
        if bad:
            report.rejected.append(text)
            report.reasons.append(f"unsupported number(s): {bad}")
            continue

        kept.append(claim)
        report.accepted += 1

    verdict.key_points = kept
    verdict.rejected_claims = report.rejected

    # A verdict whose evidence has all been stripped is not a verdict.
    if not kept and report.rejected:
        verdict.abstain = True
        verdict.confidence = 0.0

    return verdict, report


def validate_narrative(text: str, pack: EvidencePack) -> tuple[str, bool]:
    """Guard free-text prose (thesis, invalidation). Returns (text, ok)."""
    facts = _numeric_facts(pack)
    for n in (float(m) for m in NUMBER_RE.findall(text)):
        if not _number_supported(n, facts):
            return text, False
    return text, True

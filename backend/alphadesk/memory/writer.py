"""Memory writer (spec section 8, P6b).

The single most important rule here is FR-801a: **memories are written only from
verified outcomes, never mid-run from an agent's own opinion.** An agent that
could write its beliefs into its own future would compound its errors forever.
So the writer is a nightly job that reads `recommendation_outcomes` and nothing
else, and the `memory` MCP server exposes no write tool to agents.

Confidence decays with age, contradictions supersede rather than coexist, and
retrieval is bounded — memory that grows without limit becomes prompt noise.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from alphadesk.agents.contracts import MemoryProvenance, detect_memory_poisoning
from alphadesk.data.store import Store
from alphadesk.domain.types import MemoryItem

log = logging.getLogger(__name__)

DEFAULT_TTL_DAYS = 90
HALF_LIFE_DAYS = 45.0
MIN_EVIDENCE = 3            # never write a "pattern" from one observation
MIN_CONFIDENCE = 0.35       # below this a memory is not worth retrieving
MAX_RECALL = 5
CONTRADICTION_EROSION = 0.75   # confidence multiplier when contradicted but not overturned


def _overturns(new_n: int, new_confidence: float, incumbent: dict) -> bool:
    """Is the challenger strong enough to replace an established belief?

    Strictly better on one axis, no worse on the other. Anything weaker only
    erodes the incumbent's confidence, so a belief built from many observations
    survives a single opposing result.
    """
    old_n = int(incumbent.get("evidence_count", 0))
    old_confidence = float(incumbent.get("confidence", 0.0))

    if new_n < MIN_EVIDENCE:
        return False
    better_evidence = new_n > old_n and new_confidence >= old_confidence
    better_confidence = new_confidence > old_confidence and new_n >= old_n
    return better_evidence or better_confidence


def decay(confidence: float, age_days: float, half_life: float = HALF_LIFE_DAYS) -> float:
    """Exponential decay. Markets change; a permanent memory is a bug (FR-803a)."""
    return confidence * math.exp(-math.log(2) * max(age_days, 0.0) / half_life)


class MemoryWriter:
    """Nightly job. The only component in the system permitted to write memory."""

    def __init__(self, store: Store) -> None:
        self.store = store

    async def run(self, window_days: int = 180, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        outcomes = await self.store.get_outcomes(since=now - timedelta(days=window_days))
        if not outcomes:
            return {"written": 0, "superseded": 0, "expired": 0}

        written = await self._write_episodic(outcomes, now)
        written += await self._write_procedural(outcomes, now)
        expired = await self.store.expire_memories(now)

        return {"written": written, "expired": expired, "outcomes_considered": len(outcomes)}

    # ------------------------------------------------------------------ episodic

    async def _write_episodic(self, outcomes: list[dict], now: datetime) -> int:
        """Per-symbol history: what actually happened last time we called this."""
        by_symbol: dict[str, list[dict]] = defaultdict(list)
        for row in outcomes:
            if row.get("symbol"):
                by_symbol[row["symbol"]].append(row)

        written = 0
        for symbol, rows in by_symbol.items():
            if len(rows) < MIN_EVIDENCE:
                continue

            stops = sum(1 for r in rows if r.get("hit_stop"))
            targets = sum(1 for r in rows if r.get("hit_target"))
            n = len(rows)

            if stops / n >= 0.6:
                content = (
                    f"{stops} of the last {n} calls on this symbol were stopped out - "
                    f"setups here have repeatedly failed"
                )
                confidence = min(0.9, 0.4 + 0.5 * (stops / n))
            elif targets / n >= 0.6:
                content = (
                    f"{targets} of the last {n} calls on this symbol reached target - "
                    f"setups here have followed through"
                )
                confidence = min(0.9, 0.4 + 0.5 * (targets / n))
            else:
                continue

            existing = await self.store.recall(symbol, "technical", k=MAX_RECALL)
            contradictions = [
                m for m in existing
                if m.get("memory_type") == "episodic" and m.get("content") != content
            ]

            # FR-805a. A single opposing observation must NOT overturn a belief
            # built from many: that is how a memory layer becomes a weathervane.
            # A challenger must be strictly better on one axis and no worse on
            # the other. Requiring strictly-greater confidence alone would make
            # supersession impossible, since confidence is capped at 0.9.
            decisive = [m for m in contradictions if _overturns(n, confidence, m)]
            inconclusive = [m for m in contradictions if m not in decisive]

            for old in inconclusive:
                eroded = float(old.get("confidence", 0.5)) * CONTRADICTION_EROSION
                await self.store.update_memory_confidence(str(old["id"]), round(eroded, 3))
                log.info(
                    "memory on %s contradicted but not superseded (%d vs %d observations) "
                    "- confidence eroded to %.2f",
                    symbol, n, int(old.get("evidence_count", 0)), eroded,
                )

            if contradictions and not decisive:
                # The incumbent still stands. Recording a second, opposing belief
                # alongside it would leave the agent citing both.
                continue

            # AG-12: which specific outcomes this belief rests on, not just how
            # many. Without this, "confidence 0.75" and "confidence 0.75 built
            # from one outcome counted five times" are indistinguishable.
            supporting_ids = [str(r["reco_id"]) for r in rows if r.get("reco_id")]

            new_id = await self.store.write_memory({
                "scope": "symbol", "scope_key": symbol, "agent": "all",
                "memory_type": "episodic", "content": content,
                "confidence": round(confidence, 3), "evidence_count": n,
                "last_confirmed_at": now,
                "expires_at": now + timedelta(days=DEFAULT_TTL_DAYS),
                "supporting_run_ids": supporting_ids,
            })
            written += 1

            for old in decisive:
                await self.store.supersede_memory(str(old["id"]), new_id)

        return written

    # ---------------------------------------------------------------- procedural

    async def _write_procedural(self, outcomes: list[dict], now: datetime) -> int:
        """Cross-symbol lessons per regime: what works when."""
        by_regime: dict[str, list[dict]] = defaultdict(list)
        for row in outcomes:
            by_regime[row.get("regime") or "all"].append(row)

        written = 0
        for regime, rows in by_regime.items():
            if len(rows) < 20:
                continue
            wins = sum(1 for r in rows if r.get("correct"))
            rate = wins / len(rows)
            if 0.35 <= rate <= 0.6:
                continue      # unremarkable, not worth remembering

            content = (
                f"In {regime} conditions the desk's hit rate was {rate:.0%} across "
                f"{len(rows)} calls - "
                + ("size up with care" if rate > 0.6 else "be materially more selective")
            )
            await self.store.write_memory({
                "scope": "regime", "scope_key": regime, "agent": "all",
                "memory_type": "procedural", "content": content,
                "confidence": round(min(0.85, 0.3 + abs(rate - 0.5)), 3),
                "evidence_count": len(rows), "last_confirmed_at": now,
                "expires_at": now + timedelta(days=DEFAULT_TTL_DAYS),
                "supporting_run_ids": [str(r["reco_id"]) for r in rows if r.get("reco_id")],
            })
            written += 1

        return written


class MemoryReader:
    """Bounded retrieval, injected into Evidence Packs as `m*` ids (FR-804a)."""

    def __init__(self, store: Store) -> None:
        self.store = store

    async def for_symbol(
        self, symbol: str, agent: str, regime: str | None = None, k: int = MAX_RECALL,
        now: datetime | None = None,
    ) -> list[MemoryItem]:
        now = now or datetime.now(timezone.utc)
        rows = list(await self.store.recall(symbol, agent, k=k))
        if regime:
            rows += list(await self.store.recall(regime, agent, k=2))

        items: list[MemoryItem] = []
        for i, row in enumerate(rows, start=1):
            created = row.get("created_at") or now
            if isinstance(created, str):
                created = datetime.fromisoformat(created.replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)

            age_days = (now - created).total_seconds() / 86400
            confidence = decay(float(row.get("confidence", 0.5)), age_days)
            if confidence < MIN_CONFIDENCE:
                continue      # too stale to be worth prompt space

            provenance = MemoryProvenance(
                memory_id=str(row.get("id", "")),
                written_by="nightly_scorer",
                derived_from=[str(x) for x in (row.get("supporting_run_ids") or [])],
                evidence_count=int(row.get("evidence_count", 0)),
                first_seen=created,
                last_confirmed=created,
            )
            poisoning = detect_memory_poisoning(provenance, confidence)
            if poisoning:
                log.warning(
                    "memory %s (%s/%s) carries poisoning signal(s): %s",
                    provenance.memory_id, symbol, agent, poisoning,
                )

            items.append(
                MemoryItem(
                    id=f"m{i}",
                    type=row.get("memory_type", "episodic"),
                    text=str(row.get("content", "")),
                    confidence=round(confidence, 3),
                    src=provenance.as_citation()["src"],
                    as_of=created,
                )
            )

        items.sort(key=lambda m: m.confidence, reverse=True)
        return items[:k]

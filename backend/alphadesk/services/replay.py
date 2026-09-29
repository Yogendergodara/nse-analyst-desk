"""The decision audit trail: record what each analyst saw, replay it later (GAPS AG-2/3/6).

`agents/contracts.py` held the parts - prompt registry, evidence hash, schema
migration, `replay_decision` - and nothing in the product used any of them, so no
decision was ever stored and there was nothing to replay. This is the seam:

  * `build_audit` runs at the end of a cycle and captures, per analyst decision,
    the exact evidence pack, its hash, the prompt identity and the schema version.
    `Store.save_run` persists it beside the run.
  * `replay_symbol` reads it back and answers "can this decision still be
    reproduced, and if not, what changed?"

What is replayed, and what is not. The analyst *score* is always `algo_verdict`'s
(see `agents/analysts.py::run_analyst`), so it is deterministic given the stored
pack and is genuinely re-derived. The model's stance, wording and confidence are
not deterministic and are not replayed - saying otherwise would be the same
overclaim GAPS C-1 corrected.
"""

from __future__ import annotations

import logging
from typing import Any

from alphadesk.agents import contracts
from alphadesk.agents.analysts import algo_verdict
from alphadesk.algo.evidence import evidence_hash
from alphadesk.config import settings
from alphadesk.domain.types import AgentVerdict, EvidencePack

log = logging.getLogger(__name__)

SCOPE_NOTE = (
    "Replays the deterministic parts: evidence integrity (content hash), the "
    "algorithmic score re-derived from the stored inputs, and prompt identity. "
    "An LLM's stance and prose are not deterministic and are not replayed."
)


def build_audit(
    packs: dict[str, dict[str, EvidencePack]],
    verdicts: dict[str, list[AgentVerdict]],
) -> list[dict[str, Any]]:
    """One record per analyst decision: enough to replay it without the adapter."""
    records: list[dict[str, Any]] = []
    for symbol, symbol_verdicts in verdicts.items():
        for verdict in symbol_verdicts:
            pack = packs.get(symbol, {}).get(verdict.agent)
            if pack is None:
                continue
            used_llm = verdict.source == "llm"
            prompt = contracts.PROMPTS.active(f"analyst:{verdict.agent}") if used_llm else None
            records.append({
                "symbol": symbol,
                "agent": verdict.agent,
                "score": verdict.score,
                "confidence": verdict.confidence,
                "stance": verdict.stance,
                "source": verdict.source,
                "model": settings.analyst_model if used_llm else "algo",
                "evidence_hash": evidence_hash(pack),
                # An algo decision ran no prompt; blaming one for it would be wrong.
                "prompt_version": prompt.version if prompt else "",
                "prompt_checksum": prompt.checksum if prompt else "",
                "schema_version": contracts.CURRENT_SCHEMA_VERSION,
                "verdict": verdict.model_dump(mode="json"),
                "evidence": pack.model_dump(mode="json"),
            })
    return records


def _cannot(agent: str, source: str, reason: str) -> dict[str, Any]:
    return {"agent": agent, "source": source, "status": "cannot_replay",
            "differences": [reason], "migrated_from": None, "legacy_uncited_points": 0}


def _replay_one(row: dict[str, Any]) -> dict[str, Any]:
    agent, source = row["agent"], row.get("source", "algo")
    verdict = dict(row["verdict"])
    schema = row.get("schema_version") or "1.0"

    migrated_from, legacy = None, 0
    if schema != contracts.CURRENT_SCHEMA_VERSION:
        try:
            verdict = contracts.migrate_agent_output(verdict, schema)
        except contracts.SchemaError as exc:
            return _cannot(agent, source, str(exc))
        migrated_from = schema
        legacy = sum(1 for p in verdict.get("key_points", []) if p.get("legacy_uncited"))

    try:
        pack = EvidencePack.model_validate(row["evidence"])
    except Exception as exc:
        return _cannot(agent, source, f"stored evidence cannot be read: {exc}")

    # 6 dp on both sides: a NUMERIC column round-trips a float to within its scale.
    stored = {"score": round(float(row["score"]), 6)}
    fresh = algo_verdict(agent, pack)
    current = {"score": round(fresh.score, 6)}
    if source == "algo":
        stored["stance"], current["stance"] = row["stance"], fresh.stance

    record = contracts.DecisionRecord(
        run_id=str(row["run_id"]), symbol=row["symbol"], agent=agent,
        evidence_hash=row["evidence_hash"],
        prompt_version=row.get("prompt_version") or "",
        prompt_checksum=row.get("prompt_checksum") or "",
        model=row.get("model") or "", schema_version=contracts.CURRENT_SCHEMA_VERSION,
        output=stored,
    )
    prompt = contracts.PROMPTS.active(f"analyst:{agent}") if source == "llm" else None
    result = contracts.replay_decision(record, pack, prompt, current)

    # `replay_decision` words a score mismatch as model non-determinism. Here the
    # score is arithmetic, so a mismatch means the algorithm changed or the stored
    # value was altered - not that a model was noisy.
    differences = [
        d.replace("non-determinism in the model",
                  "the algorithm now scores the stored inputs differently, or the "
                  "stored value was altered")
        for d in result.differences
    ]
    return {
        "agent": agent, "source": source,
        "status": "reproduced" if result.matches else "differs",
        "differences": differences,
        "migrated_from": migrated_from, "legacy_uncited_points": legacy,
    }


async def replay_symbol(store, symbol: str, run_id: str | None = None) -> dict[str, Any]:
    """Replay every stored analyst decision for `symbol` (latest run unless named)."""
    rows = await store.get_decisions(symbol, run_id)
    if not rows:
        # Vacuous truth is the failure to avoid: nothing stored must never read
        # as "reproduced".
        return {"found": False, "symbol": symbol, "run_id": run_id, "reproduced": False,
                "decisions": [], "scope_note": SCOPE_NOTE}

    decisions = [_replay_one(r) for r in rows]
    return {
        "found": True, "symbol": symbol, "run_id": str(rows[0]["run_id"]),
        "reproduced": all(d["status"] == "reproduced" for d in decisions),
        "decisions": decisions,
        "prompt_fingerprint": contracts.PROMPTS.fingerprint(),
        "scope_note": SCOPE_NOTE,
    }

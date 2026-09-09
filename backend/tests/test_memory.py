"""Memory tests (P6b). Memory is dangerous without guardrails - these are them."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from alphadesk.data.store import MemoryStore
from alphadesk.memory.writer import (
    MIN_CONFIDENCE, MemoryReader, MemoryWriter, decay,
)


def _now():
    return datetime.now(timezone.utc)


def _outcome(symbol: str, correct: bool, stop: bool = False, target: bool = False,
             regime: str = "risk_on") -> dict:
    return {
        "symbol": symbol, "correct": correct, "hit_stop": stop, "hit_target": target,
        "regime": regime, "checked_at": _now(), "cost_adjusted_return": 2.0 if correct else -1.0,
        "benchmark_return": 0.3, "r_multiple": 1.0 if correct else -1.0,
    }


# ------------------------------------------------------------------ decay


def test_confidence_decays_with_age():
    assert decay(0.8, 0) == pytest.approx(0.8)
    assert decay(0.8, 45) == pytest.approx(0.4, abs=0.01)     # one half-life
    assert decay(0.8, 90) == pytest.approx(0.2, abs=0.01)


def test_decay_is_monotonic():
    values = [decay(0.9, d) for d in (0, 10, 30, 60, 120)]
    assert values == sorted(values, reverse=True)


# ------------------------------------------------------------------ writing


async def test_repeated_failures_become_an_episodic_memory():
    store = MemoryStore()
    for _ in range(5):
        store.outcomes[(f"r{_}", "1w")] = _outcome("TCS", correct=False, stop=True)

    stats = await MemoryWriter(store).run()
    assert stats["written"] >= 1

    memories = await store.recall("TCS", "technical")
    assert any("stopped out" in m["content"] for m in memories)


async def test_a_single_observation_is_not_a_pattern():
    """MIN_EVIDENCE - one loss must not become a durable belief."""
    store = MemoryStore()
    store.outcomes[("r1", "1w")] = _outcome("TCS", correct=False, stop=True)

    await MemoryWriter(store).run()
    assert await store.recall("TCS", "technical") == []


async def test_mixed_results_produce_no_memory():
    """Nothing was learned, so nothing should be remembered."""
    store = MemoryStore()
    for i in range(6):
        store.outcomes[(f"r{i}", "1w")] = _outcome(
            "TCS", correct=i % 2 == 0, stop=i % 2 == 1, target=i % 2 == 0
        )
    await MemoryWriter(store).run()
    assert await store.recall("TCS", "technical") == []


async def test_a_single_contradiction_does_not_overturn_an_established_belief():
    """FR-805a (corrected). One opposing result must not flip a belief built
    from many - that turns the memory layer into a weathervane."""
    store = MemoryStore()
    for i in range(8):
        store.outcomes[(f"a{i}", "1w")] = _outcome("TCS", correct=False, stop=True)
    await MemoryWriter(store).run()

    incumbent = (await store.recall("TCS", "technical"))[0]
    original_confidence = incumbent["confidence"]

    # three opposing results - enough to form a belief, not enough to overturn
    store.outcomes.clear()
    for i in range(3):
        store.outcomes[(f"b{i}", "1w")] = _outcome("TCS", correct=True, target=True)
    await MemoryWriter(store).run()

    live = await store.recall("TCS", "technical")
    contents = [m["content"] for m in live]
    assert any("stopped out" in c for c in contents), "the incumbent must survive"
    assert not any("reached target" in c for c in contents), "no coexisting opposite belief"
    assert live[0]["confidence"] < original_confidence, "but it should be eroded"


async def test_accumulated_superior_evidence_does_supersede():
    store = MemoryStore()
    for i in range(4):
        store.outcomes[(f"a{i}", "1w")] = _outcome("TCS", correct=False, stop=True)
    await MemoryWriter(store).run()

    store.outcomes.clear()
    for i in range(12):
        store.outcomes[(f"b{i}", "1w")] = _outcome("TCS", correct=True, target=True)
    await MemoryWriter(store).run()

    contents = [m["content"] for m in await store.recall("TCS", "technical")]
    assert any("reached target" in c for c in contents)
    assert not any("stopped out" in c for c in contents), "outweighed belief is superseded"


async def test_equal_evidence_both_ways_leaves_the_incumbent_standing():
    """A tie is not a reason to flip."""
    store = MemoryStore()
    for i in range(5):
        store.outcomes[(f"a{i}", "1w")] = _outcome("TCS", correct=False, stop=True)
    await MemoryWriter(store).run()

    store.outcomes.clear()
    for i in range(5):
        store.outcomes[(f"b{i}", "1w")] = _outcome("TCS", correct=True, target=True)
    await MemoryWriter(store).run()

    contents = [m["content"] for m in await store.recall("TCS", "technical")]
    assert any("stopped out" in c for c in contents)
    assert len([c for c in contents if "calls on this symbol" in c]) == 1


async def test_procedural_memory_captures_a_regime_lesson():
    store = MemoryStore()
    for i in range(30):
        store.outcomes[(f"r{i}", "1w")] = _outcome(
            f"SYM{i}", correct=i % 4 != 0, target=i % 4 != 0, regime="risk_off"
        )
    await MemoryWriter(store).run()

    memories = await store.recall("risk_off", "technical")
    assert any(m["memory_type"] == "procedural" for m in memories)


async def test_writer_is_a_no_op_without_outcomes():
    stats = await MemoryWriter(MemoryStore()).run()
    assert stats["written"] == 0


# ------------------------------------------------------------------ reading


async def test_recall_is_bounded():
    """FR-804a - unbounded memory becomes prompt noise."""
    store = MemoryStore()
    for i in range(20):
        await store.write_memory({
            "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
            "content": f"memory {i}", "confidence": 0.8, "created_at": _now(),
        })
    items = await MemoryReader(store).for_symbol("TCS", "technical")
    assert len(items) <= 5


async def test_stale_memories_are_dropped_on_read():
    store = MemoryStore()
    await store.write_memory({
        "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
        "content": "ancient", "confidence": 0.5,
        "created_at": _now() - timedelta(days=400),
    })
    await store.write_memory({
        "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
        "content": "recent", "confidence": 0.8, "created_at": _now(),
    })

    items = await MemoryReader(store).for_symbol("TCS", "technical")
    texts = [i.text for i in items]
    assert "recent" in texts
    assert "ancient" not in texts, "a 400-day-old memory has decayed below the floor"


async def test_recalled_items_carry_citable_ids():
    """Memory enters the Evidence Pack under the same citation rules as facts."""
    store = MemoryStore()
    await store.write_memory({
        "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
        "content": "breakouts here have failed", "confidence": 0.8, "created_at": _now(),
    })
    items = await MemoryReader(store).for_symbol("TCS", "technical")
    assert items and items[0].id.startswith("m")
    assert items[0].confidence >= MIN_CONFIDENCE


async def test_agents_cannot_write_memory_through_the_reader():
    """FR-801a, structurally: the read path exposes no write capability."""
    reader = MemoryReader(MemoryStore())
    assert not [m for m in dir(reader) if "write" in m.lower() or "save" in m.lower()]


# ------------------------------------------------------------ provenance (AG-10/AG-12)


async def test_recalled_items_carry_src_and_as_of_like_facts_do():
    store = MemoryStore()
    created = _now() - timedelta(days=2)
    await store.write_memory({
        "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
        "content": "breakouts here have failed", "confidence": 0.8, "created_at": created,
        "evidence_count": 5, "supporting_run_ids": ["r1", "r2", "r3", "r4", "r5"],
    })

    items = await MemoryReader(store).for_symbol("TCS", "technical")

    assert items[0].src == "memory.nightly_scorer"
    assert items[0].as_of == created


async def test_a_memory_with_no_supporting_outcomes_is_flagged(caplog):
    """AG-12: a belief with nothing behind it is a poisoning signal, not a
    quiet, ordinary memory - `write_memory` was called directly here (as every
    other reader test in this file does), which is exactly how a memory with
    no recorded provenance could arise."""
    store = MemoryStore()
    await store.write_memory({
        "scope": "symbol", "scope_key": "TCS", "agent": "all", "memory_type": "episodic",
        "content": "suspicious belief", "confidence": 0.8, "created_at": _now(),
        "evidence_count": 5,
        # no supporting_run_ids
    })

    with caplog.at_level("WARNING"):
        await MemoryReader(store).for_symbol("TCS", "technical")

    assert any("poisoning signal" in r.message for r in caplog.records)


async def test_the_writer_records_which_outcomes_a_memory_rests_on():
    """End-to-end: the writer must populate what the reader now depends on."""
    store = MemoryStore()
    for i in range(5):
        store.outcomes[(f"r{i}", "1w")] = {**_outcome("TCS", correct=False, stop=True),
                                           "reco_id": f"r{i}"}

    await MemoryWriter(store).run()

    memories = await store.recall("TCS", "technical")
    assert memories, "expected an episodic memory to have been written"
    assert sorted(memories[0]["supporting_run_ids"]) == [f"r{i}" for i in range(5)]

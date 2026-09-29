"""The decision audit trail: prompts versioned, decisions stored, decisions replayed
(GAPS AG-2, AG-3, AG-6).

`test_contracts.py` proves the pieces work in isolation - and did, while nothing
in the product used any of them, so no decision was ever stored and there was
nothing to replay. These run the cycle and replay what it stored.
"""

from __future__ import annotations

import asyncio
import copy

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents import contracts
from alphadesk.data.store import MemoryStore
from alphadesk.services import cycle, replay

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


@pytest.fixture(scope="module")
def desk():
    adapter = get_adapter("mock", 60)
    store = MemoryStore()
    result = asyncio.run(cycle.run_cycle(adapter, store=store))
    asyncio.run(store.save_run(result))
    return store, result


@pytest.fixture
def store(desk):
    """A private copy: several tests below deliberately corrupt what was stored."""
    original, _ = desk
    copy_ = MemoryStore()
    copy_.agent_outputs = copy.deepcopy(original.agent_outputs)
    return copy_


def _replay(store, symbol, run_id=None):
    return asyncio.run(replay.replay_symbol(store, symbol, run_id))


def _a_stored_symbol(desk):
    _, result = desk
    assert result.picks, "the mock desk should publish at least one pick"
    return result.picks[0].symbol


# ---------------------------------------------------------------- prompts (AG-3)


def test_every_prompt_in_use_is_registered_and_edits_change_the_fingerprint():
    """A prompt is part of the model. If editing one leaves no trace, a changed
    decision cannot be explained by 'the prompt changed'."""
    import alphadesk.agents.chief  # noqa: F401  (registration happens at import)
    import alphadesk.agents.critic  # noqa: F401
    import alphadesk.agents.research  # noqa: F401
    from alphadesk.agents import prompts  # noqa: F401

    active = contracts.PROMPTS
    for agent in ("technical", "fundamental", "news", "macro", "risk"):
        assert active.active(f"analyst:{agent}") is not None, agent
    for role in ("chief", "critic", "research"):
        assert active.active(role) is not None, role

    before = active.fingerprint()
    original = active.active("critic")
    try:
        contracts.register_prompt("critic", original.body + " (edited)")
        assert active.fingerprint() != before
        active.rollback("critic", original.version)
        assert active.fingerprint() == before, "rollback must restore the exact prompt set"
    finally:
        active.rollback("critic", original.version)


def test_re_registering_an_unchanged_prompt_is_not_a_new_version():
    """Import-time registration runs once per process per module; a reload must not
    grow the history with identical entries."""
    from alphadesk.agents import prompts  # noqa: F401

    entry = contracts.PROMPTS.active("chief")
    again = contracts.register_prompt("chief", entry.body)
    assert again.version == entry.version
    assert len([h for h in contracts.PROMPTS.history("chief")
                if h["version"] == entry.version]) == 1


# ------------------------------------------------------ storage and replay (AG-6)


def test_every_analyst_decision_behind_a_pick_is_stored_with_its_inputs(desk):
    """The gap: `agent_outputs` had zero writers, so no decision was ever stored."""
    store_, result = desk
    rows = [r for r in store_.agent_outputs if r["run_id"] == result.run_id]

    assert rows
    for pick in result.picks:
        mine = [r for r in rows if r["symbol"] == pick.symbol]
        assert len(mine) >= 3
        for r in mine:
            assert r["evidence_hash"] and r["evidence"]["facts"]
            assert r["schema_version"] == contracts.CURRENT_SCHEMA_VERSION


def test_an_untouched_decision_replays_identically(desk, store):
    symbol = _a_stored_symbol(desk)
    out = _replay(store, symbol)

    assert out["found"] and out["decisions"]
    assert out["reproduced"], out
    assert all(d["status"] == "reproduced" for d in out["decisions"])


def test_a_tampered_stored_input_is_detected_not_replayed_as_fine(store, desk):
    """The point of a hash: an input edited after the fact must not pass."""
    symbol = _a_stored_symbol(desk)
    row = next(r for r in store.agent_outputs if r["symbol"] == symbol)
    row["evidence"]["facts"][0]["value"] = "TAMPERED"

    out = _replay(store, symbol)

    assert not out["reproduced"]
    hit = next(d for d in out["decisions"] if d["agent"] == row["agent"])
    assert hit["status"] == "differs"
    assert any("evidence differs" in d for d in hit["differences"])


def test_an_edited_prompt_is_reported_against_an_llm_decision(store, desk):
    """Only LLM-sourced decisions used a prompt; an algo decision must not be
    blamed on one."""
    symbol = _a_stored_symbol(desk)
    row = next(r for r in store.agent_outputs if r["symbol"] == symbol)
    row.update(source="llm", prompt_version="an-older-version",
               prompt_checksum="0" * 16)
    row["verdict"]["source"] = "llm"

    out = _replay(store, symbol)

    hit = next(d for d in out["decisions"] if d["agent"] == row["agent"])
    assert any("prompt version differs" in d for d in hit["differences"])
    other = next(d for d in out["decisions"] if d["agent"] != row["agent"])
    assert not any("prompt" in d for d in other["differences"])


def test_a_decision_from_an_older_schema_is_migrated_not_dropped(store, desk):
    """AG-2: without migration the accuracy record silently loses everything
    written before the last schema change."""
    symbol = _a_stored_symbol(desk)
    row = next(r for r in store.agent_outputs if r["symbol"] == symbol)
    row["schema_version"] = "1.0"
    row["verdict"]["key_points"] = ["RSI is stretched", "volume is thin"]

    out = _replay(store, symbol)

    hit = next(d for d in out["decisions"] if d["agent"] == row["agent"])
    assert hit["migrated_from"] == "1.0"
    assert hit["status"] == "reproduced", hit
    assert hit["legacy_uncited_points"] == 2, "old claims must not acquire fabricated citations"


def test_an_unknown_schema_version_cannot_be_replayed_and_says_so(store, desk):
    symbol = _a_stored_symbol(desk)
    row = next(r for r in store.agent_outputs if r["symbol"] == symbol)
    row["schema_version"] = "0.1"

    out = _replay(store, symbol)

    hit = next(d for d in out["decisions"] if d["agent"] == row["agent"])
    assert hit["status"] == "cannot_replay"
    assert not out["reproduced"]


def test_replaying_a_decision_that_was_never_stored_refuses(store):
    """The null: no record must not read as 'matches' (vacuous truth)."""
    out = _replay(store, "ZZNEVER")
    assert out["found"] is False
    assert out["reproduced"] is False
    assert out["decisions"] == []


# ------------------------------------------------------------------ the endpoint


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


def test_the_replay_endpoint_requires_authentication(client):
    assert client.get("/api/decisions/RELIANCE/replay").status_code == 401


def test_the_replay_endpoint_reports_a_missing_decision_as_404(client):
    client.post("/api/auth/register", json={"email": "replay@example.com", "password": PASSWORD})
    token = client.post(
        "/api/auth/login", json={"email": "replay@example.com", "password": PASSWORD}
    ).json()["access_token"]

    res = client.get("/api/decisions/ZZNEVER/replay",
                     headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 404

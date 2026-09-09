"""MCP layer tests (P2). Least privilege is the point, so most tests attack it."""

from __future__ import annotations

import pytest

from alphadesk.mcp_servers.registry import (
    AGENT_PERMISSIONS, AGENT_WRITE_GRANTS, DATA, DESK, DOMAINS, SERVERS, TOOLS,
    PermissionError_, ScopedClient, catalogue,
)

EXPECTED_DOMAINS = {
    "market-data", "technical", "fundamentals", "news", "risk", "portfolio",
    "research", "algo", "memory", "notify", "backtest",
}


# ------------------------------------------------------------------ packaging


def test_there_are_exactly_two_servers():
    """Eleven processes bought nothing. The domain tag enforces least privilege,
    not the packaging - so the surface ships as two servers."""
    assert set(SERVERS) == {DATA, DESK}


def test_all_eleven_domains_survive_the_consolidation():
    """Collapsing the packaging must not lose a single permission unit."""
    assert DOMAINS == EXPECTED_DOMAINS


def test_the_split_is_read_versus_write():
    """The only boundary that matters: can this tool change state?"""
    data_writes = [t for t in SERVERS[DATA].tools if t.writes]
    assert data_writes == [], f"the data server must be side-effect free, found {data_writes}"
    assert SERVERS[DESK].write_tools, "every write lives on the desk server"


def test_every_tool_is_served_by_exactly_one_server():
    served = [t.qualified for s in SERVERS.values() for t in s.tools]
    assert sorted(served) == sorted(TOOLS)
    assert len(served) == len(set(served))


def test_every_tool_has_a_description_and_schema():
    for name, tool in TOOLS.items():
        assert tool.description.strip(), f"{name} has no description"
        assert tool.json_schema()["type"] == "object"
        assert tool.domain in DOMAINS


def test_required_params_are_declared_in_the_schema():
    schema = TOOLS["technical.get_indicators"].json_schema()
    assert "symbol" in schema["properties"]
    assert schema["required"] == ["symbol"]


def test_catalogue_renders_for_the_console():
    entries = catalogue()
    assert len(entries) == 2
    assert all(e["tool_count"] > 0 for e in entries)
    assert all(e["domains"] for e in entries)
    assert sum(len(e["write_tools"]) for e in entries) > 0


def test_the_market_surface_is_read_only():
    """NFR-506 - no tool anywhere places, modifies or cancels an order."""
    banned = ("order", "trade", "buy", "sell", "execute", "square_off")
    for name in TOOLS:
        bare = name.split(".", 1)[1]
        assert not any(b in bare.lower() for b in banned), (
            f"{name} looks like an execution surface"
        )


# ------------------------------------------------------------------ scoping


def test_each_analyst_is_bound_to_its_own_mandate():
    tech = ScopedClient("technical")
    assert tech.can("technical", "get_indicators")[0]
    assert not tech.can("fundamentals", "get_ratios")[0]
    assert not tech.can("news", "get_news")[0]

    fund = ScopedClient("fundamental")
    assert fund.can("fundamentals", "get_ratios")[0]
    assert not fund.can("technical", "get_indicators")[0]


def test_analyst_scopes_are_genuinely_different():
    """If they all saw everything, fusion would be measuring one opinion."""
    scopes = {a: AGENT_PERMISSIONS[a] for a in
              ["technical", "fundamental", "news", "macro", "risk"]}
    assert len({frozenset(s) for s in scopes.values()}) == len(scopes)


def test_chief_has_no_market_data_access():
    """The Chief judges what analysts return; it does not fetch its own data."""
    chief = ScopedClient("chief")
    assert not chief.can("market-data", "get_quote")[0]
    assert not chief.can("technical", "get_indicators")[0]
    assert chief.can("portfolio", "get_positions")[0]


async def test_calling_outside_the_mandate_raises_and_is_traced():
    client = ScopedClient("technical")
    with pytest.raises(PermissionError_):
        await client.call("fundamentals", "get_ratios", symbol="TCS")

    assert len(client.traces) == 1
    assert client.traces[0].error and "no access" in client.traces[0].error


def test_unknown_domain_and_tool_are_rejected():
    client = ScopedClient("technical")
    assert not client.can("nonexistent", "x")[0]
    assert not client.can("technical", "nonexistent")[0]


def test_available_tools_reflects_the_mandate():
    tech = ScopedClient("technical").available_tools()
    domains = {t.domain for t in tech}
    assert domains == AGENT_PERMISSIONS["technical"]
    assert not any(t.writes for t in tech), "an analyst gets no write tools"


def test_unknown_agent_is_rejected():
    with pytest.raises(PermissionError_):
        ScopedClient("impostor")


# ------------------------------------------------------------------ writes


def test_agents_cannot_write_memory():
    """FR-801a, structurally - an agent must not write into its own future."""
    for agent in ["technical", "fundamental", "news", "macro", "risk", "chief", "research"]:
        client = ScopedClient(agent)
        ok, reason = client.can("memory", "write_memory")
        assert not ok, f"{agent} can write memory"
        assert "write tool" in reason


def test_only_the_nightly_scorer_may_write_memory():
    assert ScopedClient("scorer").can("memory", "write_memory")[0]
    assert AGENT_WRITE_GRANTS["scorer"] == {"memory.write_memory"}


def test_only_the_research_agent_may_save_a_dossier():
    assert ScopedClient("research").can("research", "save_dossier")[0]
    assert not ScopedClient("fundamental").can("research", "save_dossier")[0]
    assert ScopedClient("fundamental").can("research", "get_dossier")[0]


def test_no_agent_can_raise_a_notification():
    """C-4. Alerts are owned end to end by the deterministic trigger engine, so
    no alert can ever originate from a model decision - not even the Chief's."""
    assert "notify.queue_notification" not in TOOLS
    assert not [t for t in TOOLS.values() if t.domain == "notify" and t.writes]
    for agent in AGENT_PERMISSIONS:
        assert not ScopedClient(agent).can("notify", "queue_notification")[0]


def test_chief_judges_and_does_not_fetch():
    """C-4. The doc says the Chief calls no data tools; the matrix must agree."""
    chief = ScopedClient("chief")
    for domain in ("market-data", "technical", "fundamentals", "news", "algo", "notify"):
        tool = next(t for t in TOOLS.values() if t.domain == domain)
        assert not chief.can(domain, tool.name)[0], f"Chief must not reach {domain}"
    assert chief.can("risk", "position_size")[0]
    assert chief.can("portfolio", "get_positions")[0]
    assert chief.can("research", "get_dossier")[0]


# ------------------------------------------------------------------ tracing


async def test_successful_calls_are_traced_with_latency():
    """FR-703 - every invocation is observable."""
    client = ScopedClient(
        "technical", handlers={"technical.get_indicators": lambda symbol: {"rsi14": 55}}
    )
    result = await client.call("technical", "get_indicators", symbol="TCS")

    assert result == {"rsi14": 55}
    assert len(client.traces) == 1
    trace = client.traces[0]
    assert trace.agent == "technical" and trace.tool == "get_indicators"
    assert trace.domain == "technical" and trace.server == DATA
    assert trace.error is None and trace.latency_ms >= 0


async def test_handler_errors_are_traced_and_reraised():
    def boom(**_):
        raise RuntimeError("vendor down")

    client = ScopedClient("technical", handlers={"technical.get_indicators": boom})
    with pytest.raises(RuntimeError):
        await client.call("technical", "get_indicators", symbol="TCS")

    assert client.traces[0].error == "vendor down"


# ------------------------------------------------------------- the wired route


def test_the_permissions_endpoint_actually_answers():
    """The failure this test exists for: `server.tools` is a `list` (a
    `@property` on `ServerSpec`), but `/api/mcp/permissions/{agent}` called
    `.values()` on it - a leftover from when it was a dict. Every registry-level
    test above exercises `ScopedClient`/`catalogue()` directly and passed
    regardless, because none of them go through the actual HTTP route the MCP
    Console calls. This one does."""
    import alphadesk.api.app as app_module
    from fastapi.testclient import TestClient

    with TestClient(app_module.app) as client:
        resp = client.get("/api/mcp/permissions/technical")

    assert resp.status_code == 200
    body = resp.json()
    assert body["agent"] == "technical"
    assert body["allowed"], "a permitted agent must show at least one allowed tool"
    assert body["blocked"], "least privilege means something must be blocked too"

"""Architectural tests.

Spec NFR-506: advisory only is enforced by CI, not by convention. If someone
adds an order-placement path, this suite fails before it ships.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "alphadesk"
PY_FILES = sorted(ROOT.rglob("*.py"))

# Broker order-placement surfaces. Substring match is intentional: these should
# not appear anywhere in the codebase, including in comments or strings.
FORBIDDEN = [
    "place_order",
    "modify_order",
    "cancel_order",
    "order_place",
    "/orders",
    "TRANSACTION_TYPE_BUY",
    "TRANSACTION_TYPE_SELL",
    "PRODUCT_MIS",
    "VARIETY_REGULAR",
]

ALLOWED_TO_MENTION = {"test_architecture.py"}


def test_no_order_placement_anywhere():
    hits = []
    for path in PY_FILES:
        if path.name in ALLOWED_TO_MENTION:
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                hits.append(f"{path.relative_to(ROOT)}: '{token}'")
    assert not hits, (
        "AlphaDesk is advisory only. Order-placement surface found:\n  " + "\n  ".join(hits)
    )


# Every method the vendor interface is allowed to have. Adding one is a
# deliberate act that has to be made here first, which is the point: it is how a
# `place_order` cannot arrive as a quiet diff to an adapter.
READ_ONLY_ADAPTER_METHODS = {
    "universe", "history", "intraday", "scrip_status", "stream", "corporate_actions",
    "financials", "earnings",
}

WRITE_VERBS = (
    "order", "place", "buy", "sell", "trade", "execute", "square",
    "modify", "cancel", "submit", "margin", "fund",
)


def test_adapter_protocol_exposes_no_write_methods():
    """The market data interface must stay read-only by shape, not by discipline."""
    src = (ROOT / "adapters" / "base.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    protocol = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "MarketDataAdapter"
    )
    methods = {n.name for n in protocol.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    unexpected = methods - READ_ONLY_ADAPTER_METHODS
    assert not unexpected, (
        "new adapter methods must be added to READ_ONLY_ADAPTER_METHODS after "
        f"someone confirms they are read-only: {sorted(unexpected)}"
    )
    assert methods == READ_ONLY_ADAPTER_METHODS, (
        f"adapter protocol lost a method: {sorted(READ_ONLY_ADAPTER_METHODS - methods)}"
    )


def test_no_adapter_method_name_suggests_a_trade():
    """Belt and braces: even a correctly-allowlisted name must not read as one
    that moves money."""
    offenders = [
        name for name in READ_ONLY_ADAPTER_METHODS
        if any(verb in name.lower() for verb in WRITE_VERBS)
    ]
    assert not offenders, f"these names imply execution: {offenders}"


def test_api_exposes_no_trading_routes():
    src = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    for banned in ["/api/orders", "/api/trade", "/api/execute", "/api/broker/order"]:
        assert banned not in src, f"trading route {banned} must not exist"


def test_every_agent_has_a_scoped_fact_allowlist():
    """Analyst independence is enforced at the data layer (spec 5.3.1)."""
    from alphadesk.agents.analysts import ANALYSTS
    from alphadesk.algo.evidence import AGENT_FACTS

    assert set(ANALYSTS) == set(AGENT_FACTS), "every analyst needs an explicit fact scope"
    for agent, scopes in AGENT_FACTS.items():
        assert scopes, f"{agent} has an empty scope"

    # The whole point is that they see different things.
    assert AGENT_FACTS["technical"] != AGENT_FACTS["fundamental"]
    assert "fundamental" not in AGENT_FACTS["technical"]
    assert "technical" not in AGENT_FACTS["fundamental"]


def test_disclaimer_is_present_in_the_api():
    src = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert "Not investment advice" in src
    assert "SEBI" in src


@pytest.mark.parametrize("module", ["compute", "algo"])
def test_deterministic_layers_never_import_the_llm(module: str):
    """Design law: algorithms produce every number, with no model in the loop."""
    for path in (ROOT / module).rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "anthropic" not in text.lower(), f"{path.name} must stay LLM-free"
        assert "from alphadesk.agents" not in text, f"{path.name} must not depend on agents"

"""MCP server: market-data + technical + algo tools.

Agents reach data only through MCP (spec FR-702). The tool surface here is
read-only by construction — there is deliberately no order tool.

Run standalone:   python -m alphadesk.mcp_servers.market_data
Register with a client (e.g. Claude Desktop / Claude Code):
    command: python   args: ["-m", "alphadesk.mcp_servers.market_data"]
"""

from __future__ import annotations

import json
from typing import Any

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.adapters.universe import sector_of
from alphadesk.algo import factors, ranker
from alphadesk.algo import risk as riskmod
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import regime as regime_mod
from alphadesk.compute import screener
from alphadesk.config import settings
from alphadesk.domain.constants import market_status

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool
except ImportError:  # pragma: no cover
    Server = None  # type: ignore

adapter = get_adapter(settings.market_adapter, settings.universe_size)


# ------------------------------------------------------------------ tool impls


def _history(symbol: str, days: int = 400):
    df = adapter.history(symbol.upper(), days)
    bench = adapter.index_history(days)["close"].reindex(df.index).ffill().bfill()
    return ind_mod.compute_all(df, bench)


def get_quote(symbol: str) -> dict[str, Any]:
    symbol = symbol.upper()
    return {
        "symbol": symbol,
        "ltp": adapter.last_price(symbol),
        "sector": sector_of(symbol),
        "market_status": market_status(),
        "source": "market-data.get_quote",
    }


def get_indicators(symbol: str) -> dict[str, Any]:
    ind = ind_mod.latest_indicator_set(symbol.upper(), _history(symbol))
    return {"data": ind.model_dump(mode="json"), "source": "technical.get_indicators",
            "as_of": ind.ts.isoformat()}


def detect_patterns(symbol: str) -> dict[str, Any]:
    df = _history(symbol)
    return {
        "data": {
            "patterns": [p.model_dump() for p in pat_mod.detect(df)],
            "levels": pat_mod.support_resistance(df),
        },
        "source": "technical.detect_patterns",
    }


def get_scrip_status(symbol: str) -> dict[str, Any]:
    st = adapter.scrip_status(symbol.upper())
    blocked, why = st.blocked
    return {"data": {**st.model_dump(), "blocked": blocked, "block_reason": why},
            "source": "market-data.get_scrip_status"}


def position_size(symbol: str, capital: float = 0, risk_pct: float = 0) -> dict[str, Any]:
    df = _history(symbol)
    ind = ind_mod.latest_indicator_set(symbol.upper(), df)
    fvol = riskmod.forecast_volatility(df["close"].tail(120))
    status = adapter.scrip_status(symbol.upper())
    profile = riskmod.build_profile(
        ind, pat_mod.detect(df), fvol,
        capital=capital or None, risk_pct=risk_pct or None,
        impact_cost=status.impact_cost, status=status,
    )
    return {"data": profile.model_dump(mode="json"), "source": "risk.position_size"}


def get_regime() -> dict[str, Any]:
    index_df = adapter.index_history(400)
    inds = {}
    for u in adapter.universe()[:150]:
        df = adapter.history(u["symbol"], 260)
        if len(df) >= 210:
            inds[u["symbol"]] = ind_mod.latest_indicator_set(u["symbol"], ind_mod.compute_all(df))
    breadth = 100 * sum(1 for i in inds.values() if i.close > i.ema200) / max(len(inds), 1)
    reg, detail = regime_mod.classify(index_df, breadth, adapter.vix())
    return {"data": {"regime": reg.value, **detail}, "source": "algo.get_regime"}


def rank_universe(limit: int = 15) -> dict[str, Any]:
    """Stages 1+2 — the full deterministic funnel, no LLM."""
    index_df = adapter.index_history(400)
    bench = index_df["close"]
    inds, hists = {}, {}
    for u in adapter.universe():
        df = adapter.history(u["symbol"], 400)
        if len(df) < 210:
            continue
        e = ind_mod.compute_all(df, bench.reindex(df.index).ffill().bfill())
        hists[u["symbol"]] = e
        inds[u["symbol"]] = ind_mod.latest_indicator_set(u["symbol"], e)

    breadth = 100 * sum(1 for i in inds.values() if i.close > i.ema200) / max(len(inds), 1)
    reg, _ = regime_mod.classify(index_df, breadth, adapter.vix())
    statuses = {s: adapter.scrip_status(s) for s in inds}
    cands, rejected = screener.screen(inds, statuses, reg, limit=settings.screen_output)

    syms = [c.symbol for c in cands]
    fs = factors.compute({s: inds[s] for s in syms}, {s: sector_of(s) for s in syms},
                         {s: adapter.fundamentals(s) for s in syms})
    pats = {s: pat_mod.detect(hists[s]) for s in syms}
    ranked = ranker.rank(syms, inds, fs, pats, reg, limit=limit)

    return {
        "data": {
            "regime": reg.value,
            "screened": len(cands),
            "rejected": len(rejected),
            "ranked": [
                {"symbol": c.symbol, "probability": c.probability,
                 "technical_score": c.technical_score, "factor_composite": c.factor_composite,
                 "sector": sector_of(c.symbol)}
                for c in ranked
            ],
        },
        "source": "algo.rank",
    }


TOOLS: dict[str, tuple[Any, str, dict]] = {
    "get_quote": (get_quote, "Latest price and market status for an NSE symbol.",
                  {"symbol": {"type": "string"}}),
    "get_indicators": (get_indicators, "Computed technical indicators for a symbol.",
                       {"symbol": {"type": "string"}}),
    "detect_patterns": (detect_patterns, "Detected chart patterns and support/resistance levels.",
                        {"symbol": {"type": "string"}}),
    "get_scrip_status": (get_scrip_status,
                         "NSE surveillance state: circuit band, ASM/GSM, F&O ban, impact cost.",
                         {"symbol": {"type": "string"}}),
    "position_size": (position_size,
                      "Risk-budgeted entry, stop, targets and quantity for a symbol.",
                      {"symbol": {"type": "string"}, "capital": {"type": "number"},
                       "risk_pct": {"type": "number"}}),
    "get_regime": (get_regime, "Current market regime with breadth, VIX and index trend.", {}),
    "rank_universe": (rank_universe,
                      "Run the deterministic funnel (screen + factor/ML rank) and return the "
                      "top candidates. No LLM involved.",
                      {"limit": {"type": "integer"}}),
}


def build_server():  # pragma: no cover - exercised by an MCP client
    if Server is None:
        raise RuntimeError("pip install mcp to run the MCP server")

    server = Server("alphadesk-market-data")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=name,
                description=desc,
                inputSchema={
                    "type": "object",
                    "properties": props,
                    "required": [k for k in props if k == "symbol"],
                },
            )
            for name, (_, desc, props) in TOOLS.items()
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        if name not in TOOLS:
            raise ValueError(f"unknown tool: {name}")
        fn = TOOLS[name][0]
        result = fn(**{k: v for k, v in (arguments or {}).items() if v not in (None, "")})
        return [TextContent(type="text", text=json.dumps(result, default=str, indent=2))]

    return server


async def main() -> None:  # pragma: no cover
    server = build_server()
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


if __name__ == "__main__":  # pragma: no cover
    import asyncio

    asyncio.run(main())

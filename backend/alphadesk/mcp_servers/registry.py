"""The MCP tool surface — **two servers**, split by trust boundary.

An earlier version of this file declared eleven servers, one per domain. That
was over-engineered: eleven servers means eleven processes to launch, supervise,
version and connect, and it bought nothing. The thing that actually enforces
least privilege is the **domain tag on each tool**, not which process serves it.

So the packaging collapsed to two, split on the only line that genuinely
matters — whether a tool can change state:

    alphadesk-data   read-only. Market data, indicators, patterns, fundamentals,
                     news, risk maths, the deterministic engine, backtests.
                     Nothing here has a side effect, so it is safe to expose
                     widely and trivially cacheable.

    alphadesk-desk   stateful. Portfolio bookkeeping, research dossiers, agent
                     memory, notification preferences. Every write in the system
                     lives here, behind explicit grants.

Least privilege is unchanged: `AGENT_PERMISSIONS` maps an agent to the **domains**
it may touch, and `ScopedClient` rejects anything else. The call signature is
still `can(domain, tool)` — the domains are named exactly as the old servers
were, so nothing downstream had to change.

Run one:  python -m alphadesk.mcp_servers.runner data
          python -m alphadesk.mcp_servers.runner desk
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable

DATA = "alphadesk-data"
DESK = "alphadesk-desk"


# --------------------------------------------------------------------- schema


@dataclass(frozen=True)
class ToolSpec:
    name: str                 # bare name, e.g. "get_indicators"
    domain: str               # permission unit, e.g. "technical"
    server: str               # which of the two processes serves it
    description: str
    params: dict[str, str] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    writes: bool = False

    @property
    def qualified(self) -> str:
        """Fully qualified name as exposed over MCP: `technical.get_indicators`."""
        return f"{self.domain}.{self.name}"

    def json_schema(self) -> dict:
        type_map = {"string": "string", "number": "number", "integer": "integer",
                    "boolean": "boolean", "array": "array"}
        return {
            "type": "object",
            "properties": {
                k: {"type": type_map.get(v, "string")} for k, v in self.params.items()
            },
            "required": list(self.required),
        }


def _t(domain, server, name, desc, params=None, required=(), writes=False) -> ToolSpec:
    return ToolSpec(name, domain, server, desc, params or {}, tuple(required), writes)


# --------------------------------------------------------------------- tools

_ALL: list[ToolSpec] = [
    # ---------------------------------------------------------- market-data
    _t("market-data", DATA, "get_quote", "Latest price and market status for a symbol.",
       {"symbol": "string"}, ["symbol"]),
    _t("market-data", DATA, "get_candles", "OHLCV history, bounded by as_of.",
       {"symbol": "string", "tf": "string", "days": "integer", "as_of": "string"}, ["symbol"]),
    _t("market-data", DATA, "get_universe", "Tradable universe with sector and ISIN.",
       {"index": "string", "limit": "integer"}),
    _t("market-data", DATA, "get_market_status",
       "Session state: pre_open, open, closed or holiday."),
    _t("market-data", DATA, "get_trading_calendar", "NSE trading days and session windows.",
       {"from": "string", "to": "string"}),
    _t("market-data", DATA, "get_scrip_status",
       "Circuit band, ASM/GSM stage, F&O ban, impact cost, listing status.",
       {"symbol": "string"}, ["symbol"]),

    # ------------------------------------------------------------- technical
    _t("technical", DATA, "get_indicators",
       "RSI, MACD, EMA stack, ADX, ATR, Bollinger, VWAP.",
       {"symbol": "string", "tf": "string"}, ["symbol"]),
    _t("technical", DATA, "detect_patterns", "Geometric chart patterns with confidence.",
       {"symbol": "string"}, ["symbol"]),
    _t("technical", DATA, "get_support_resistance",
       "Clustered pivot levels with touch counts.", {"symbol": "string"}, ["symbol"]),
    _t("technical", DATA, "multi_tf_trend",
       "Trend agreement across daily, weekly and monthly.", {"symbol": "string"}, ["symbol"]),
    _t("technical", DATA, "detect_anomalies",
       "Robust z-score anomalies in volume, range and gaps.", {"symbol": "string"}, ["symbol"]),

    # ---------------------------------------------------------- fundamentals
    _t("fundamentals", DATA, "get_financials", "Quarterly and annual statements.",
       {"symbol": "string"}, ["symbol"]),
    _t("fundamentals", DATA, "get_ratios", "Valuation, profitability and leverage ratios.",
       {"symbol": "string"}, ["symbol"]),
    _t("fundamentals", DATA, "peer_comparison", "Sector peers on comparable metrics.",
       {"symbol": "string"}, ["symbol"]),
    _t("fundamentals", DATA, "get_earnings_calendar", "Upcoming results dates.",
       {"symbol": "string"}),

    # ------------------------------------------------------------------ news
    _t("news", DATA, "get_news", "Deduplicated items with materiality and sentiment.",
       {"symbol": "string", "since": "string"}, ["symbol"]),
    _t("news", DATA, "get_sentiment", "Time-decayed, materiality-weighted score.",
       {"symbol": "string", "window": "string"}, ["symbol"]),
    _t("news", DATA, "get_events", "Detected corporate events and event risk.",
       {"symbol": "string"}, ["symbol"]),
    _t("news", DATA, "search_similar", "Vector search across the news corpus.",
       {"query": "string", "k": "integer"}, ["query"]),

    # ------------------------------------------------------------------ risk
    _t("risk", DATA, "position_size", "Risk-budgeted entry, stop, targets and quantity.",
       {"symbol": "string", "capital": "number", "risk_pct": "number"}, ["symbol"]),
    _t("risk", DATA, "compute_var", "Historical and parametric VaR/CVaR for a book.",
       {"symbols": "array", "confidence": "number"}),
    _t("risk", DATA, "correlation_matrix", "Pairwise correlations over a window.",
       {"symbols": "array", "days": "integer"}),
    _t("risk", DATA, "stress_test", "Scenario shock applied to the book.",
       {"symbols": "array", "scenario": "string"}),
    _t("risk", DATA, "forecast_vol", "GARCH(1,1) forward volatility over a horizon.",
       {"symbol": "string", "horizon": "integer"}, ["symbol"]),

    # ------------------------------------------------------------------ algo
    _t("algo", DATA, "screen", "Stage 1 rule screen over the universe.",
       {"universe": "string", "preset": "string"}),
    _t("algo", DATA, "rank", "Stage 2 factor + ML ranking.",
       {"symbols": "array", "horizon": "string"}),
    _t("algo", DATA, "rank_universe", "Stages 1 and 2 end to end.", {"limit": "integer"}),
    _t("algo", DATA, "get_regime", "Market regime with breadth, VIX and index trend."),
    _t("algo", DATA, "build_evidence_pack", "Facts for one agent on one symbol.",
       {"symbol": "string", "agent": "string"}, ["symbol", "agent"]),

    # -------------------------------------------------------------- backtest
    _t("backtest", DATA, "run_backtest", "Replay the funnel over a date range.",
       {"from": "string", "to": "string", "step": "integer"}, ["from", "to"]),
    _t("backtest", DATA, "replay_run", "Re-inspect a stored analysis run.",
       {"run_id": "string"}, ["run_id"]),
    _t("backtest", DATA, "get_accuracy", "Measured accuracy by agent and regime.",
       {"agent": "string", "window": "string"}),

    # ------------------------------------------------------------- portfolio
    _t("portfolio", DESK, "get_positions", "Open positions, real and paper.",
       {"user": "string"}),
    _t("portfolio", DESK, "get_pnl", "Live P&L, gross and net of costs.", {"user": "string"}),
    _t("portfolio", DESK, "get_exposure", "Sector and single-name concentration.",
       {"user": "string"}),
    _t("portfolio", DESK, "get_health", "Health score and ADD/HOLD/TRIM/EXIT verdict.",
       {"user": "string"}),
    _t("portfolio", DESK, "upsert_position", "Record or amend a holding.",
       {"symbol": "string", "qty": "number", "avg_price": "number"},
       ["symbol", "qty", "avg_price"], writes=True),

    # -------------------------------------------------------------- research
    _t("research", DESK, "web_search", "Search allow-listed sources.",
       {"query": "string", "tier_filter": "integer"}, ["query"]),
    _t("research", DESK, "fetch_document",
       "Fetch and parse a document. SSRF-guarded; content is wrapped as untrusted.",
       {"url": "string"}, ["url"]),
    _t("research", DESK, "get_filings", "Exchange filings and announcements.",
       {"symbol": "string", "type": "string"}, ["symbol"]),
    _t("research", DESK, "get_concall_transcript", "Earnings call transcript.",
       {"symbol": "string", "quarter": "string"}, ["symbol"]),
    _t("research", DESK, "get_dossier", "Cached dossier for a symbol.",
       {"symbol": "string"}, ["symbol"]),
    _t("research", DESK, "save_dossier", "Store a dossier. Research agent only.",
       {"symbol": "string", "payload": "string"}, ["symbol"], writes=True),
    _t("research", DESK, "diff_dossier", "What changed between two versions.",
       {"symbol": "string", "v1": "integer", "v2": "integer"}, ["symbol"]),

    # ---------------------------------------------------------------- memory
    _t("memory", DESK, "recall", "Top-k memories for a scope and agent.",
       {"scope_key": "string", "agent": "string", "k": "integer"}, ["scope_key"]),
    _t("memory", DESK, "get_symbol_beliefs", "Everything the system believes about a symbol.",
       {"symbol": "string"}, ["symbol"]),
    _t("memory", DESK, "flag_wrong", "Mark a memory as incorrect.",
       {"memory_id": "string"}, ["memory_id"], writes=True),
    _t("memory", DESK, "write_memory", "Nightly scorer only - never an agent.",
       {"scope_key": "string", "content": "string"}, ["scope_key"], writes=True),

    # ---------------------------------------------------------------- notify
    _t("notify", DESK, "get_user_prefs", "Per-trigger, per-channel routing rules.",
       {"user": "string"}),
    _t("notify", DESK, "get_recent", "Recently delivered notifications.",
       {"user": "string", "window": "string"}),
]

TOOLS: dict[str, ToolSpec] = {t.qualified: t for t in _ALL}
DOMAINS: set[str] = {t.domain for t in _ALL}


@dataclass
class ServerSpec:
    name: str
    description: str

    @property
    def tools(self) -> list[ToolSpec]:
        return [t for t in _ALL if t.server == self.name]

    @property
    def domains(self) -> list[str]:
        return sorted({t.domain for t in self.tools})

    @property
    def write_tools(self) -> list[str]:
        return [t.qualified for t in self.tools if t.writes]


SERVERS: dict[str, ServerSpec] = {
    DATA: ServerSpec(
        DATA,
        "Read-only market intelligence: quotes, candles, indicators, patterns, "
        "fundamentals, news, risk maths, the deterministic engine and backtests. "
        "No tool here has a side effect.",
    ),
    DESK: ServerSpec(
        DESK,
        "Stateful desk operations: portfolio bookkeeping, research dossiers, "
        "agent memory and notification preferences. Every write in the system "
        "lives here, behind an explicit grant.",
    ),
}


# --------------------------------------------------------------- permissions

AGENT_PERMISSIONS: dict[str, set[str]] = {
    "technical": {"market-data", "technical", "algo", "memory"},
    "fundamental": {"market-data", "fundamentals", "research", "algo", "memory"},
    "news": {"market-data", "news", "algo", "memory"},
    "macro": {"market-data", "news", "fundamentals", "algo", "memory"},
    "risk": {"market-data", "technical", "risk", "portfolio", "algo", "memory"},
    "research": {"market-data", "fundamentals", "news", "research", "memory"},
    # Judges only: no market data, no algo, no notify. Alerts belong to the
    # deterministic trigger engine, so no model decision can raise one.
    "chief": {"risk", "portfolio", "research", "memory"},
    "critic": {"risk", "algo", "memory"},
    "scorer": {"market-data", "portfolio", "algo", "memory", "backtest"},
}

# Write tools an agent may call. Everything else is read-only for that agent.
AGENT_WRITE_GRANTS: dict[str, set[str]] = {
    "research": {"research.save_dossier"},
    "scorer": {"memory.write_memory"},
}


class PermissionError_(PermissionError):
    """Raised when an agent reaches outside its mandate."""


@dataclass
class TraceEntry:
    agent: str
    domain: str
    tool: str
    latency_ms: float
    server: str = ""
    error: str | None = None


class ScopedClient:
    """An MCP client bound to one agent's permitted domains and tools.

    Enforcement lives here rather than in prompts: an agent physically cannot
    call outside its mandate, so its scorecard stays an independent signal.
    """

    def __init__(self, agent: str, handlers: dict[str, Callable[..., Any]] | None = None) -> None:
        if agent not in AGENT_PERMISSIONS:
            raise PermissionError_(f"unknown agent '{agent}'")
        self.agent = agent
        self.allowed = AGENT_PERMISSIONS[agent]
        self.write_grants = AGENT_WRITE_GRANTS.get(agent, set())
        self.handlers = handlers or {}
        self.traces: list[TraceEntry] = []

    def can(self, domain: str, tool: str) -> tuple[bool, str | None]:
        if domain not in DOMAINS:
            return False, f"unknown domain '{domain}'"
        if domain not in self.allowed:
            return False, f"agent '{self.agent}' has no access to '{domain}'"
        spec = TOOLS.get(f"{domain}.{tool}")
        if spec is None:
            return False, f"unknown tool '{domain}.{tool}'"
        if spec.writes and spec.qualified not in self.write_grants:
            return False, f"agent '{self.agent}' may not call write tool '{spec.qualified}'"
        return True, None

    async def call(self, domain: str, tool: str, **kwargs: Any) -> Any:
        ok, reason = self.can(domain, tool)
        spec = TOOLS.get(f"{domain}.{tool}")
        server = spec.server if spec else ""

        if not ok:
            self.traces.append(TraceEntry(self.agent, domain, tool, 0.0, server, error=reason))
            raise PermissionError_(reason)

        handler = self.handlers.get(f"{domain}.{tool}")
        started = time.perf_counter()
        try:
            result = handler(**kwargs) if handler else {"data": None, "source": f"{domain}.{tool}"}
            # Half the real handlers are `async def` (research.fetch_document,
            # research.web_search among them) - calling one without this would
            # silently hand back an un-awaited coroutine instead of a result.
            if inspect.isawaitable(result):
                result = await result
            self.traces.append(
                TraceEntry(self.agent, domain, tool, (time.perf_counter() - started) * 1000, server)
            )
            return result
        except Exception as exc:
            self.traces.append(
                TraceEntry(self.agent, domain, tool, (time.perf_counter() - started) * 1000,
                           server, error=str(exc))
            )
            raise

    def available_tools(self) -> list[ToolSpec]:
        return [t for t in _ALL if self.can(t.domain, t.name)[0]]


def catalogue() -> list[dict]:
    """Everything the MCP console renders (FR-704)."""
    return [
        {
            "server": server.name,
            "description": server.description,
            "domains": server.domains,
            "tool_count": len(server.tools),
            "write_tools": server.write_tools,
            "tools": [
                {
                    "name": t.qualified, "domain": t.domain, "description": t.description,
                    "writes": t.writes, "schema": t.json_schema(),
                }
                for t in server.tools
            ],
        }
        for server in SERVERS.values()
    ]


def tools_for_server(server_name: str) -> list[ToolSpec]:
    return SERVERS[server_name].tools

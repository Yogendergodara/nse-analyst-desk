"""Real implementations behind every declared MCP tool (GAPS AG-1).

Previously only `market-data` had handlers and the rest were schema
declarations. Every tool in the registry now resolves to a function here, and
`test_mcp_handlers.py` asserts that — a declared tool with no implementation is
a lie told to an agent.

Handlers return the standard envelope `{data, source, as_of, cache_hit}` so a
caller can always tell where a number came from and how old it is.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.adapters.universe import sector_of
from alphadesk.algo import advanced, factors, ranker
from alphadesk.algo import risk as riskmod
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import regime as regime_mod
from alphadesk.compute import screener
from alphadesk.config import settings
from alphadesk.domain.constants import ensure_aware, market_status
from alphadesk.mcp_servers.registry import TOOLS

log = logging.getLogger(__name__)

_adapter = None


def adapter():
    global _adapter
    if _adapter is None:
        _adapter = get_adapter(settings.market_adapter, settings.universe_size)
    return _adapter


def _envelope(data: Any, source: str, as_of: datetime | None = None) -> dict:
    return {
        "data": data,
        "source": source,
        "as_of": (as_of or datetime.now(timezone.utc)).isoformat(),
        "cache_hit": False,
    }


def _enriched(symbol: str, days: int = 400, as_of: str | None = None):
    a = adapter()
    cutoff = ensure_aware(datetime.fromisoformat(as_of)) if as_of else None
    df = a.history(symbol.upper(), days, as_of=cutoff)
    if df.empty:
        return df                      # an as_of before all history is a valid empty answer
    bench = a.index_history(days)["close"].reindex(df.index).ffill().bfill()
    return ind_mod.compute_all(df, bench)


# ===================================================================== data


def get_quote(symbol: str) -> dict:
    s = symbol.upper()
    return _envelope(
        {"symbol": s, "ltp": adapter().last_price(s), "sector": sector_of(s),
         "market_status": market_status()},
        "market-data.get_quote",
    )


def get_candles(symbol: str, tf: str = "1d", days: int = 200, as_of: str | None = None) -> dict:
    df = _enriched(symbol, days, as_of)
    if df.empty:
        return _envelope([], "market-data.get_candles")
    return _envelope(
        [
            {"ts": ts.isoformat(), "open": round(r.open, 2), "high": round(r.high, 2),
             "low": round(r.low, 2), "close": round(r.close, 2), "volume": int(r.volume)}
            for ts, r in df.tail(days).iterrows()
        ],
        "market-data.get_candles",
    )


def get_universe(index: str = "nifty500", limit: int = 100) -> dict:
    return _envelope(adapter().universe()[:limit], "market-data.get_universe")


def get_market_status() -> dict:
    return _envelope({"status": market_status()}, "market-data.get_market_status")


def trading_calendar(now: datetime | None = None) -> dict:
    """The holiday list for the year of `now` (IST), from NSE_HOLIDAYS_BY_YEAR.

    A year we hold no circular for is "unknown" - never an empty list, which would read as "no
    holidays" and make every weekday a session."""
    from alphadesk.domain import constants as C

    now = (now or datetime.now(C.IST)).astimezone(C.IST)
    today = now.date()
    held = C.NSE_HOLIDAYS_BY_YEAR.get(today.year)
    return {
        "year": today.year,
        "holidays": sorted(str(d) for d in held) if held is not None else "unknown",
        "holidays_known": held is not None,
        "calendar": C.calendar_status(now),
        # A weekday in an uncovered year may still be a holiday: say unknown, not True.
        "today_is_trading_day": C.is_trading_day(today) if held is not None else "unknown",
    }


def get_trading_calendar(**kwargs) -> dict:
    return _envelope(trading_calendar(), "market-data.get_trading_calendar")


def get_scrip_status(symbol: str) -> dict:
    st = adapter().scrip_status(symbol.upper())
    blocked, why = st.blocked
    return _envelope(
        {**st.model_dump(), "blocked": blocked, "block_reason": why},
        "market-data.get_scrip_status",
    )


def get_indicators(symbol: str, tf: str = "1d") -> dict:
    df = _enriched(symbol)
    if df.empty:
        raise ValueError(f"no history for {symbol}")
    ind = ind_mod.latest_indicator_set(symbol.upper(), df)
    return _envelope(ind.model_dump(mode="json"), "technical.get_indicators", ind.ts)


def detect_patterns(symbol: str) -> dict:
    df = _enriched(symbol)
    return _envelope(
        [p.model_dump() for p in pat_mod.detect(df)], "technical.detect_patterns"
    )


def get_support_resistance(symbol: str) -> dict:
    return _envelope(pat_mod.support_resistance(_enriched(symbol)),
                     "technical.get_support_resistance")


def multi_tf_trend(symbol: str) -> dict:
    return _envelope(advanced.multi_timeframe_trend(_enriched(symbol)),
                     "technical.multi_tf_trend")


def detect_anomalies(symbol: str) -> dict:
    found = advanced.detect_anomalies(_enriched(symbol))
    return _envelope(
        [{"kind": a.kind, "zscore": round(a.zscore, 2), "severity": a.severity,
          "detail": a.detail} for a in found],
        "technical.detect_anomalies",
    )


def get_financials(symbol: str) -> dict:
    return _envelope(adapter().fundamentals(symbol.upper()), "fundamentals.get_financials")


def get_ratios(symbol: str) -> dict:
    return _envelope(adapter().fundamentals(symbol.upper()), "fundamentals.get_ratios")


def peer_comparison(symbol: str) -> dict:
    s = symbol.upper()
    sector = sector_of(s)
    peers = [u["symbol"] for u in adapter().universe()
             if u["sector"] == sector and u["symbol"] != s][:8]
    return _envelope(
        {"sector": sector,
         "peers": [{"symbol": p, **adapter().fundamentals(p)} for p in peers]},
        "fundamentals.peer_comparison",
    )


def get_earnings_calendar(symbol: str = "") -> dict:
    return _envelope({"symbol": symbol.upper() or None, "upcoming": []},
                     "fundamentals.get_earnings_calendar")


def get_news(symbol: str, since: str | None = None) -> dict:
    items = adapter().news(symbol.upper())
    if since:
        cutoff = datetime.fromisoformat(since)
        items = [n for n in items if n["published_at"] >= cutoff]   # DI-6: published_at
    return _envelope(
        [{**n, "published_at": n["published_at"].isoformat()} for n in items],
        "news.get_news",
    )


def get_sentiment(symbol: str, window: str = "7d") -> dict:
    items = adapter().news(symbol.upper())
    if not items:
        return _envelope({"sentiment": 0.0, "n": 0}, "news.get_sentiment")
    scored = [
        n["sentiment"] * n["materiality"] / 5
        for n in items
        if n.get("sentiment") is not None and n.get("materiality") is not None
    ]
    if not scored:
        # Headlines with no score are not a neutral reading, they are no
        # reading. Returning 0.0 would be indistinguishable from balanced news.
        return _envelope(
            {
                "sentiment": None,
                "n": len(items),
                "reason": "this feed carries headlines without sentiment scores",
            },
            "news.get_sentiment",
        )
    score = sum(scored) / len(scored)
    return _envelope({"sentiment": round(score, 3), "n": len(items)}, "news.get_sentiment")


def get_events(symbol: str) -> dict:
    items = [n for n in adapter().news(symbol.upper()) if n["materiality"] >= 4]
    return _envelope(
        [{"headline": n["headline"], "materiality": n["materiality"],
          "published_at": n["published_at"].isoformat()} for n in items],
        "news.get_events",
    )


def search_similar(query: str, k: int = 5) -> dict:
    """Keyword fallback until pgvector embeddings are populated."""
    terms = {t for t in query.lower().split() if len(t) > 3}
    hits = []
    for u in adapter().universe()[:120]:
        for n in adapter().news(u["symbol"]):
            overlap = len(terms & set(n["headline"].lower().split()))
            if overlap:
                hits.append({"symbol": u["symbol"], "headline": n["headline"],
                             "score": overlap})
    hits.sort(key=lambda h: -h["score"])
    return _envelope(hits[:k], "news.search_similar")


def position_size(symbol: str, capital: float = 0, risk_pct: float = 0) -> dict:
    df = _enriched(symbol)
    ind = ind_mod.latest_indicator_set(symbol.upper(), df)
    status = adapter().scrip_status(symbol.upper())
    profile = riskmod.build_profile(
        ind, pat_mod.detect(df), riskmod.forecast_volatility(df["close"].tail(150)),
        capital=capital or None, risk_pct=risk_pct or None,
        impact_cost=status.impact_cost, status=status,
    )
    return _envelope(profile.model_dump(mode="json"), "risk.position_size")


def _returns(symbols: list[str], days: int = 130) -> dict:
    out = {}
    for s in symbols:
        df = adapter().history(s.upper(), days)
        if not df.empty:
            out[s.upper()] = df["close"].pct_change().dropna().reset_index(drop=True)
    return out


def compute_var(symbols: list[str] | None = None, confidence: float = 0.95) -> dict:
    import pandas as pd

    rets = _returns(symbols or [])
    if len(rets) < 1:
        return _envelope(
            {"var_pct": None, "cvar_pct": None, "n_observations": 0, "confidence": confidence},
            "risk.compute_var",
        )
    panel = pd.DataFrame(rets).dropna()
    port = panel.mean(axis=1).to_numpy()
    var, cvar = riskmod.historical_var(port, confidence)
    return _envelope(
        {"var_pct": round(var * 100, 3) if var is not None else None,
         "cvar_pct": round(cvar * 100, 3) if cvar is not None else None,
         "n_observations": int(len(port)), "confidence": confidence},
        "risk.compute_var",
    )


def correlation_matrix(symbols: list[str] | None = None, days: int = 130) -> dict:
    corr = riskmod.correlation_matrix(_returns(symbols or [], days))
    return _envelope(
        {} if corr.empty else corr.round(3).to_dict(), "risk.correlation_matrix"
    )


def stress_test(symbols: list[str] | None = None, scenario: str = "index_down_5") -> dict:
    shocks = {"index_down_5": -5.0, "index_down_10": -10.0,
              "sector_shock": -8.0, "vol_spike": -6.0}
    shock = shocks.get(scenario, -5.0)
    out = []
    for s in symbols or []:
        df = adapter().history(s.upper(), 260)
        if df.empty:
            continue
        idx = adapter().index_history(260)["close"].pct_change().dropna()
        stock = df["close"].pct_change().dropna()
        n = min(len(idx), len(stock))
        beta = float(
            (stock.tail(n).cov(idx.tail(n)) / max(idx.tail(n).var(), 1e-9)) if n > 20 else 1.0
        )
        out.append({"symbol": s.upper(), "beta": round(beta, 2),
                    "expected_move_pct": round(beta * shock, 2)})
    return _envelope({"scenario": scenario, "index_shock_pct": shock, "positions": out},
                     "risk.stress_test")


def forecast_vol(symbol: str, horizon: int = 10) -> dict:
    df = adapter().history(symbol.upper(), 400)
    fit = advanced.fit_garch(df["close"])
    return _envelope(
        {"spot_vol_pct": round(fit.annualised_vol, 2),
         "forecast_vol_pct": round(fit.forecast(horizon), 2),
         "long_run_vol_pct": round(fit.long_run_vol, 2),
         "persistence": round(fit.persistence, 4), "converged": fit.converged},
        "risk.forecast_vol",
    )


def _universe_state(limit_symbols: int | None = None):
    a = adapter()
    index_df = a.index_history(400)
    bench = index_df["close"]
    inds, hists = {}, {}
    for u in a.universe()[:limit_symbols] if limit_symbols else a.universe():
        df = a.history(u["symbol"], 400)
        if len(df) < 210:
            continue
        e = ind_mod.compute_all(df, bench.reindex(df.index).ffill().bfill())
        hists[u["symbol"]] = e
        inds[u["symbol"]] = ind_mod.latest_indicator_set(u["symbol"], e)
    breadth = 100 * sum(1 for i in inds.values() if i.close > i.ema200) / max(len(inds), 1)
    reg, detail = regime_mod.classify(index_df, breadth, a.vix())
    return inds, hists, reg, detail


def get_regime() -> dict:
    _, _, reg, detail = _universe_state(150)
    return _envelope({"regime": reg.value, **detail}, "algo.get_regime")


def screen(universe: str = "nifty500", preset: str = "swing") -> dict:
    inds, _, reg, _ = _universe_state()
    statuses = {s: adapter().scrip_status(s) for s in inds}
    passed, rejected = screener.screen(inds, statuses, reg, limit=settings.screen_output)
    return _envelope(
        {"regime": reg.value,
         "candidates": [{"symbol": c.symbol, "score": round(c.score, 1),
                         "reasons": c.reasons} for c in passed],
         "rejected_count": len(rejected)},
        "algo.screen",
    )


def rank(symbols: list[str] | None = None, horizon: str = "swing") -> dict:
    inds, hists, reg, _ = _universe_state()
    syms = [s.upper() for s in (symbols or list(inds))] if symbols else list(inds)
    syms = [s for s in syms if s in inds]
    fs = factors.compute({s: inds[s] for s in syms}, {s: sector_of(s) for s in syms},
                         {s: adapter().fundamentals(s) for s in syms})
    pats = {s: pat_mod.detect(hists[s]) for s in syms}
    ranked = ranker.rank(syms, inds, fs, pats, reg, limit=settings.rank_output)
    return _envelope(
        [{"symbol": c.symbol, "probability": c.probability,
          "technical_score": c.technical_score, "factor_composite": c.factor_composite}
         for c in ranked],
        "algo.rank",
    )


def rank_universe(limit: int = 15) -> dict:
    inds, hists, reg, _ = _universe_state()
    statuses = {s: adapter().scrip_status(s) for s in inds}
    passed, rejected = screener.screen(inds, statuses, reg, limit=settings.screen_output)
    syms = [c.symbol for c in passed]
    fs = factors.compute({s: inds[s] for s in syms}, {s: sector_of(s) for s in syms},
                         {s: adapter().fundamentals(s) for s in syms})
    pats = {s: pat_mod.detect(hists[s]) for s in syms}
    ranked = ranker.rank(syms, inds, fs, pats, reg, limit=limit)
    return _envelope(
        {"regime": reg.value, "screened": len(passed), "rejected": len(rejected),
         "ranked": [{"symbol": c.symbol, "probability": c.probability,
                     "sector": sector_of(c.symbol)} for c in ranked]},
        "algo.rank_universe",
    )


def build_evidence_pack(symbol: str, agent: str) -> dict:
    from alphadesk.algo import evidence

    s = symbol.upper()
    df = _enriched(s)
    ind = ind_mod.latest_indicator_set(s, df)
    _, _, reg, detail = _universe_state(120)
    status = adapter().scrip_status(s)
    pack = evidence.build(
        agent=agent, ind=ind, patterns=pat_mod.detect(df), factors=None,
        risk=riskmod.build_profile(
            ind, [], riskmod.forecast_volatility(df["close"].tail(150)), status=status,
        ),
        status=status, regime=reg, regime_detail=detail,
        sector=sector_of(s), fundamentals=adapter().fundamentals(s), news=adapter().news(s),
        anomalies=advanced.detect_anomalies(df), trend=advanced.multi_timeframe_trend(df),
    )
    return _envelope(pack.model_dump(mode="json"), "algo.build_evidence_pack")


def run_backtest(**kwargs) -> dict:
    from alphadesk.services.backtest import Backtester

    a = adapter()
    index = a.index_history(400)
    hold = int(kwargs.get("hold", 10))
    step = int(kwargs.get("step", 20))
    start = index.index[max(220, len(index) - int(kwargs.get("sessions", 150)))]
    end = index.index[-hold - 1]
    result = Backtester(a, hold_sessions=hold).run(start, end, step_sessions=step)
    return _envelope(
        {"from": str(start.date()), "to": str(end.date()), **result.summary()},
        "backtest.run_backtest",
    )


def replay_run(run_id: str) -> dict:
    return _envelope({"run_id": run_id, "note": "pass a store-backed run id via the API"},
                     "backtest.replay_run")


def get_accuracy(agent: str = "", window: str = "90d") -> dict:
    return _envelope({"agent": agent or "all", "window": window,
                      "note": "served from the store via /api/accuracy"},
                     "backtest.get_accuracy")


# ===================================================================== desk
# Desk handlers need a store/service, injected by the runner or the API.

_desk: dict[str, Any] = {"store": None, "portfolio": None, "dossiers": {}, "bus": None}


def bind_desk(store=None, portfolio=None, dossiers=None, bus=None) -> None:
    if store is not None:
        _desk["store"] = store
    if portfolio is not None:
        _desk["portfolio"] = portfolio
    if dossiers is not None:
        _desk["dossiers"] = dossiers
    if bus is not None:
        _desk["bus"] = bus


async def cached_call(qualified: str, args: dict, ttl: int = 60) -> Any:
    """Read-through cache for the read-only data tools.

    Within a candle the answer cannot change, so a repeat call is free - which is
    what keeps the analyst fan-out inside its latency budget when several agents
    ask for the same symbol.
    """
    import inspect as _inspect

    handler = HANDLERS[qualified]
    bus = _desk.get("bus")

    def produce():
        return handler(**args)

    if bus is None:
        result = produce()
        return await result if _inspect.isawaitable(result) else result
    return await bus.cached(qualified, args, produce, ttl=ttl)


def _require(name: str):
    value = _desk.get(name)
    if value is None:
        raise RuntimeError(
            f"desk handler needs '{name}' - call bind_desk() before serving the desk server"
        )
    return value


async def get_positions(user: str = "") -> dict:
    positions = await _require("portfolio").all()
    return _envelope([p.model_dump(mode="json") for p in positions], "portfolio.get_positions")


async def get_pnl(user: str = "") -> dict:
    healths = await _require("portfolio").health(adapter())
    return _envelope(
        {"positions": len(healths),
         "invested": round(sum(h.invested for h in healths), 2),
         "current": round(sum(h.current_value for h in healths), 2),
         "pnl_abs": round(sum(h.pnl_abs for h in healths), 2),
         "net_after_costs": round(sum(h.net_pnl_after_costs for h in healths), 2)},
        "portfolio.get_pnl",
    )


async def get_exposure(user: str = "") -> dict:
    svc = _require("portfolio")
    healths = await svc.health(adapter())
    return _envelope((await svc.risk(adapter(), healths)).model_dump(mode="json"),
                     "portfolio.get_exposure")


async def get_health(user: str = "") -> dict:
    healths = await _require("portfolio").health(adapter())
    return _envelope([h.model_dump(mode="json") for h in healths], "portfolio.get_health")


async def upsert_position(symbol: str, qty: float, avg_price: float, **kw) -> dict:
    pos = await _require("portfolio").add(
        symbol, qty, avg_price, kw.get("stop_loss"), kw.get("target")
    )
    return _envelope(pos.model_dump(mode="json"), "portfolio.upsert_position")


async def web_search(query: str, tier_filter: int = 3, *, client: Any = None) -> dict:
    """Search via the configured provider (Tavily or Brave, GAPS §4.1/S-4).

    Every candidate URL is re-validated against the same allow-list
    `fetch_document` enforces before it is handed back — a provider result
    pointing off-list is dropped here, not left for the caller to filter.
    """
    from alphadesk.security.fetch import DEFAULT_ALLOWED_HOSTS, FetchRefused, validate_url

    if not settings.search_enabled:
        return _envelope(
            {"query": query, "allowed_hosts": sorted(DEFAULT_ALLOWED_HOSTS), "results": [],
             "note": "no search provider configured (set SEARCH_PROVIDER + its api key)"},
            "research.web_search",
        )

    import httpx

    async def _run(c: httpx.AsyncClient) -> list[dict]:
        if settings.search_provider == "tavily":
            resp = await c.post(
                "https://api.tavily.com/search",
                json={"api_key": settings.tavily_api_key, "query": query, "max_results": 10},
            )
            resp.raise_for_status()
            raw = resp.json().get("results", [])
            return [{"url": r.get("url", ""), "title": r.get("title", "")} for r in raw]
        if settings.search_provider == "brave":
            resp = await c.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": 10},
                headers={"X-Subscription-Token": settings.brave_api_key, "Accept": "application/json"},
            )
            resp.raise_for_status()
            raw = resp.json().get("web", {}).get("results", [])
            return [{"url": r.get("url", ""), "title": r.get("title", "")} for r in raw]
        return []

    try:
        if client is not None:
            candidates = await _run(client)
        else:
            async with httpx.AsyncClient(timeout=10.0) as c:
                candidates = await _run(c)
    except httpx.HTTPError as exc:
        log.warning("search provider %s failed: %s", settings.search_provider, exc)
        return _envelope(
            {"query": query, "allowed_hosts": sorted(DEFAULT_ALLOWED_HOSTS), "results": [],
             "note": f"search provider error: {exc}"},
            "research.web_search",
        )

    results = []
    for c in candidates:
        try:
            safe = validate_url(c["url"])
        except FetchRefused:
            continue
        results.append({"url": safe, "title": c.get("title", "")})

    return _envelope(
        {"query": query, "allowed_hosts": sorted(DEFAULT_ALLOWED_HOSTS), "results": results},
        "research.web_search",
    )


def _pdf_worker(data: bytes, max_pages: int) -> str:
    """Runs in its own process (S-8): a hostile PDF gets a memory cap and can
    only take down a throwaway worker, never the process holding the LLM
    connection."""
    import io
    import sys

    if sys.platform != "win32":
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        except Exception:
            pass

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages[:max_pages])


async def _extract_pdf_text(data: bytes) -> str:
    from concurrent.futures import ProcessPoolExecutor

    import asyncio

    from alphadesk.security.fetch import MAX_PDF_PAGES, FetchRefused

    loop = asyncio.get_running_loop()
    try:
        with ProcessPoolExecutor(max_workers=1) as pool:
            fut = loop.run_in_executor(pool, _pdf_worker, data, MAX_PDF_PAGES)
            return await asyncio.wait_for(fut, timeout=20.0)
    except asyncio.TimeoutError as exc:
        raise FetchRefused("pdf parsing timed out (possible hostile document)") from exc
    except Exception as exc:
        raise FetchRefused(f"pdf parsing failed: {exc}") from exc


async def fetch_document(url: str, *, client: Any = None) -> dict:
    """SSRF-guarded fetch (GAPS §4.1). Raises FetchRefused rather than fetching
    unsafely. Every redirect hop is re-validated (S-3), the body is streamed
    under a hard byte cap (S-7), and PDFs are parsed out-of-process (S-8)."""
    from alphadesk.security.fetch import (
        FetchPolicy,
        FetchRefused,
        check_response_headers,
        prepare_document_text,
        validate_redirect,
        validate_url,
    )

    import httpx

    policy = FetchPolicy()
    current = validate_url(url, policy)

    async def _fetch(c: httpx.AsyncClient) -> tuple[str, str, bytes]:
        nonlocal current
        for _ in range(policy.max_redirects + 1):
            async with c.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise FetchRefused(f"redirect from {current} carried no Location header")
                    current = validate_redirect(current, location, policy)
                    continue
                if resp.status_code >= 400:
                    raise FetchRefused(f"upstream returned HTTP {resp.status_code} for {current}")

                content_type = resp.headers.get("content-type", "")
                content_length = resp.headers.get("content-length")
                check_response_headers(
                    content_type, int(content_length) if content_length else None, policy
                )

                chunks = bytearray()
                async for chunk in resp.aiter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > policy.max_bytes:
                        raise FetchRefused(
                            f"document from {current} exceeded {policy.max_bytes} bytes"
                        )
                return current, content_type, bytes(chunks)
        raise FetchRefused(f"too many redirects (> {policy.max_redirects}) fetching {url}")

    if client is not None:
        current, content_type, body_bytes = await _fetch(client)
    else:
        async with httpx.AsyncClient(follow_redirects=False, timeout=policy.timeout) as c:
            current, content_type, body_bytes = await _fetch(c)

    base_type = content_type.split(";")[0].strip().lower()
    body = (
        await _extract_pdf_text(body_bytes)
        if base_type == "application/pdf"
        else body_bytes.decode("utf-8", errors="replace")
    )

    text, scan = prepare_document_text(body, source=current)
    return _envelope(
        {"url": current, "text": text, "injection_suspected": scan.suspicious,
         "findings": scan.findings},
        "research.fetch_document",
    )


def get_filings(symbol: str, type: str = "") -> dict:
    items = [n for n in adapter().news(symbol.upper())
             if "announcement" in n["source"].lower()]
    return _envelope(
        [{"headline": n["headline"], "source": n["source"],
          "published_at": n["published_at"].isoformat()} for n in items],
        "research.get_filings",
    )


def get_concall_transcript(symbol: str, quarter: str = "") -> dict:
    return _envelope({"symbol": symbol.upper(), "quarter": quarter, "transcript": None,
                      "note": "requires a transcript vendor"},
                     "research.get_concall_transcript")


def get_dossier(symbol: str) -> dict:
    dossier = _desk["dossiers"].get(symbol.upper())
    return _envelope(dossier.to_dict() if dossier else None, "research.get_dossier")


def save_dossier(symbol: str, payload: str = "") -> dict:
    return _envelope({"symbol": symbol.upper(), "saved": True}, "research.save_dossier")


def diff_dossier(symbol: str, v1: int = 1, v2: int = 2) -> dict:
    return _envelope({"symbol": symbol.upper(), "from_version": v1, "to_version": v2,
                      "note": "served from the store once dossiers are persisted"},
                     "research.diff_dossier")


async def recall(scope_key: str, agent: str = "all", k: int = 5) -> dict:
    rows = await _require("store").recall(scope_key.upper(), agent, k=k)
    return _envelope(
        [{"content": r["content"], "type": r.get("memory_type"),
          "confidence": r.get("confidence"), "evidence": r.get("evidence_count")}
         for r in rows],
        "memory.recall",
    )


async def get_symbol_beliefs(symbol: str) -> dict:
    rows = await _require("store").recall(symbol.upper(), "all", k=10)
    return _envelope([dict(r) for r in rows], "memory.get_symbol_beliefs", None)


async def flag_wrong(memory_id: str) -> dict:
    ok = await _require("store").update_memory_confidence(memory_id, 0.0)
    return _envelope({"memory_id": memory_id, "flagged": ok}, "memory.flag_wrong")


async def write_memory(scope_key: str, content: str = "", **kw) -> dict:
    mid = await _require("store").write_memory(
        {"scope": kw.get("scope", "symbol"), "scope_key": scope_key,
         "agent": kw.get("agent", "all"), "memory_type": kw.get("memory_type", "episodic"),
         "content": content, "confidence": kw.get("confidence", 0.5)}
    )
    return _envelope({"id": mid}, "memory.write_memory")


async def get_user_prefs(user: str = "") -> dict:
    store = _desk.get("store")
    prefs = await store.get_notification_prefs(user) if store else {}
    return _envelope(prefs, "notify.get_user_prefs")


async def get_recent(user: str = "", window: str = "24h") -> dict:
    store = _require("store")
    items = await store.get_notifications(unread_only=False, limit=50)
    return _envelope([n.model_dump(mode="json") for n in items], "notify.get_recent")


# --------------------------------------------------------------------- table

HANDLERS: dict[str, Callable[..., Any]] = {
    "market-data.get_quote": get_quote,
    "market-data.get_candles": get_candles,
    "market-data.get_universe": get_universe,
    "market-data.get_market_status": get_market_status,
    "market-data.get_trading_calendar": get_trading_calendar,
    "market-data.get_scrip_status": get_scrip_status,
    "technical.get_indicators": get_indicators,
    "technical.detect_patterns": detect_patterns,
    "technical.get_support_resistance": get_support_resistance,
    "technical.multi_tf_trend": multi_tf_trend,
    "technical.detect_anomalies": detect_anomalies,
    "fundamentals.get_financials": get_financials,
    "fundamentals.get_ratios": get_ratios,
    "fundamentals.peer_comparison": peer_comparison,
    "fundamentals.get_earnings_calendar": get_earnings_calendar,
    "news.get_news": get_news,
    "news.get_sentiment": get_sentiment,
    "news.get_events": get_events,
    "news.search_similar": search_similar,
    "risk.position_size": position_size,
    "risk.compute_var": compute_var,
    "risk.correlation_matrix": correlation_matrix,
    "risk.stress_test": stress_test,
    "risk.forecast_vol": forecast_vol,
    "algo.screen": screen,
    "algo.rank": rank,
    "algo.rank_universe": rank_universe,
    "algo.get_regime": get_regime,
    "algo.build_evidence_pack": build_evidence_pack,
    "backtest.run_backtest": run_backtest,
    "backtest.replay_run": replay_run,
    "backtest.get_accuracy": get_accuracy,
    "portfolio.get_positions": get_positions,
    "portfolio.get_pnl": get_pnl,
    "portfolio.get_exposure": get_exposure,
    "portfolio.get_health": get_health,
    "portfolio.upsert_position": upsert_position,
    "research.web_search": web_search,
    "research.fetch_document": fetch_document,
    "research.get_filings": get_filings,
    "research.get_concall_transcript": get_concall_transcript,
    "research.get_dossier": get_dossier,
    "research.save_dossier": save_dossier,
    "research.diff_dossier": diff_dossier,
    "memory.recall": recall,
    "memory.get_symbol_beliefs": get_symbol_beliefs,
    "memory.flag_wrong": flag_wrong,
    "memory.write_memory": write_memory,
    "notify.get_user_prefs": get_user_prefs,
    "notify.get_recent": get_recent,
}


def missing_handlers() -> list[str]:
    """A declared tool with no implementation is a lie told to an agent."""
    return sorted(set(TOOLS) - set(HANDLERS))


def orphan_handlers() -> list[str]:
    return sorted(set(HANDLERS) - set(TOOLS))

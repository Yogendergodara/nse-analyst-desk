"""FastAPI app: REST + WebSocket hub.

Read-only with respect to the market — there is no order endpoint here and there
will not be one (spec D2/NFR-506); tests/test_architecture.py enforces it.

Everything is persisted through the Store abstraction, so the same code runs
against Postgres or in memory depending on what is reachable.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import datetime, timezone
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from alphadesk.api import auth_routes, decision_routes, filtered_routes, notify_routes
from alphadesk.api.contracts import IdempotencyStore
from alphadesk.api.middleware import (
    IdempotencyMiddleware, RateLimitMiddleware, TimeoutMiddleware, VersionMiddleware,
)
from alphadesk.api.ws_endpoint import Hub
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.data.ingest_quality import TickGate
from alphadesk.tracing import configure_otel, start_trace, tracer
from alphadesk.api.deps import (
    AdminUser, ApiError, CurrentUser, correlation_id, error_response, requires,
    set_auth_service,
)
from alphadesk.security.auth import AuthService, Role

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.adapters.universe import name_of, sector_of
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.config import settings
from alphadesk.data.cache import get_bus, reset_bus
from alphadesk.data.store import get_store, reset_store
from alphadesk.data.company_facts import CompanyFactsIndex
from alphadesk.data.psu_list import load_psu_list, merge_ownership
from alphadesk.data.company_tags import CompanyTags
from alphadesk.services.size_bands import market_cap_in_crore
from alphadesk.domain.constants import calendar_status, market_status
from alphadesk.notify.dispatcher import (
    ChannelPref, Dispatcher, EmailChannel, InAppChannel, WebhookChannel, WebPushChannel,
)
from alphadesk.notify.scheduler import DigestScheduler
from alphadesk.notify.preferences import (
    EscalationLog, IdentityStore, PreferenceStore, RuleStore,
)
from alphadesk.observability import metrics, new_correlation_id, record_cycle
from alphadesk.notify.triggers import engine as notifier
from alphadesk.algo import dividend as dividend_mod
from alphadesk.algo import ranker
from alphadesk.algo import leadlag as ll_mod
from alphadesk.services import cycle as cycle_mod
from alphadesk.services import search as search_mod
from alphadesk.services import themes as themes_mod
from alphadesk.services.cycle import run_cycle
from alphadesk.services.portfolio import PortfolioService

log = logging.getLogger(__name__)

DISCLAIMER = (
    "Educational and research use only. Not investment advice. "
    "Not a SEBI-registered research analyst or investment adviser."
)

async def _startup() -> None:
    store = await get_store(settings.database_url)
    bus = await get_bus(settings.redis_url)
    STATE["store"] = store
    STATE["bus"] = bus
    STATE["portfolio"] = PortfolioService(store)

    # Backed by the store, so accounts survive a restart. Without it every
    # restart wiped the directory - people re-registered constantly, and
    # `positions.user_id` referenced rows that were never written, so adding a
    # position failed with a foreign key violation.
    auth = AuthService(store=store)
    restored = await auth.load()
    if restored:
        log.info("restored %d account(s)", restored)

    STATE["auth"] = auth
    set_auth_service(auth)
    hub.auth_service = auth          # the socket now authenticates too
    configure_otel(settings.otlp_endpoint)

    # A trained model that is never loaded is a model that never ran. If
    # there is none, or it is unreadable, ranking stays on the factor score.
    if ranker.load_model():
        log.info("ranker model: %s", ranker.model_state())
    else:
        log.info("no ranker model - stage 2 runs on factors alone")
    if settings.seed_admin_email and settings.seed_admin_password:
        try:
            admin = auth.register(
                settings.seed_admin_email, settings.seed_admin_password, role=Role.ADMIN
            )
            admin.verified = True
            auth._persist(admin)      # the flag has to survive too
            log.info("seeded admin account %s", admin.email)
        except Exception as exc:
            log.warning("admin seed skipped: %s", exc)

    from alphadesk.mcp_servers.handlers import bind_desk

    bind_desk(store=store, portfolio=STATE["portfolio"], bus=bus)
    if not bus.distributed:
        log.warning(
            "cache/bus is in-process - this deployment cannot run more than one "
            "API worker without clients seeing different snapshots"
        )

    dispatcher = Dispatcher(store=store)
    dispatcher.register(InAppChannel(broadcast=_ws_broadcast), ChannelPref(min_severity="LOW"))

    # N-3: channels were written but never registered. Each one registers only
    # when it is actually configured, so an unconfigured channel is absent
    # rather than permanently failing.
    push = WebPushChannel(settings.vapid_public_key, settings.vapid_private_key, store=store)
    if push.configured:
        restored_push = await push.load()
        if restored_push:
            log.info("restored %d push subscription(s)", restored_push)
        dispatcher.register(push, ChannelPref(min_severity="HIGH"))
        STATE["web_push"] = push
        log.info("web push channel registered")

    if settings.smtp_host and settings.notify_email_to:
        dispatcher.register(
            EmailChannel(
                host=settings.smtp_host, port=settings.smtp_port,
                user=settings.smtp_user, password=settings.smtp_password,
                sender=settings.smtp_from or settings.smtp_user,
                recipients=[e.strip() for e in settings.notify_email_to.split(",") if e.strip()],
            ),
            ChannelPref(min_severity="HIGH"),
        )
        log.info("email channel registered")

    if settings.telegram_webhook_url:
        dispatcher.register(
            WebhookChannel(settings.telegram_webhook_url, name="telegram"),
            ChannelPref(min_severity="HIGH"),
        )
        log.info("telegram channel registered")

    STATE["dispatcher"] = dispatcher
    # Backed by the store, so a restart does not silently revert everyone's
    # notification settings - which fails in the dangerous direction: a trigger
    # the user turned off comes back on, and quiet hours stop applying.
    STATE["identities"] = IdentityStore(store)
    STATE["preferences"] = PreferenceStore(store)
    STATE["rules"] = RuleStore(store)

    loaded = {
        "identities": await STATE["identities"].load(),
        "preferences": await STATE["preferences"].load(),
        "rules": await STATE["rules"].load(),
    }
    if any(loaded.values()):
        log.info("restored notification state: %s", loaded)

    # The dispatcher consults these on every delivery. Without them a user's
    # quiet hours, disabled triggers and channel choices are collected by the
    # UI, stored, and then ignored at the only moment they matter.
    dispatcher.preferences = STATE["preferences"]
    dispatcher.identities = STATE["identities"]

    # N-8: the clock that actually fires digests. Without it a user can
    # subscribe to the pre-open brief and never receive one.
    STATE["digests"] = DigestScheduler(
        STATE["preferences"], dispatcher=dispatcher, store=store
    )
    STATE["digest_task"] = asyncio.create_task(STATE["digests"].run())
    STATE["escalations"] = EscalationLog(store)
    STATE["company_tags"] = CompanyTags(store)
    tagged = await STATE["company_tags"].load()
    if tagged:
        log.info("loaded industry tags for %d companies", tagged)
    STATE["company_facts"] = CompanyFactsIndex(store)
    facts_loaded = await STATE["company_facts"].load()
    if facts_loaded:
        log.info("loaded founding-year / ownership facts for %d companies", facts_loaded)
    # DIPAM's list of listed CPSEs/PFIs is what "PSU" means (H14). None = unavailable, logged by
    # the loader: PSU queries then say so instead of answering "no PSUs".
    STATE["psu_list"] = load_psu_list()
    if STATE["psu_list"] is not None:
        log.info("loaded DIPAM's PSU list: %d universe symbols (%d DIPAM names unmatched)",
                 len(STATE["psu_list"].by_symbol), STATE["psu_list"].unmatched)
    # A repeat filtered query after a restart must not re-research what was already researched.
    await filtered_routes.rehydrate_cache(store)
    restored = await STATE["escalations"].load()
    if restored:
        log.info("restored %d escalation record(s)", restored)
    log.info("notification channels: %s", ", ".join(sorted(dispatcher.channels)))

    await store.upsert_scrips(adapter.universe())
    log.info("store backend: %s", store.kind)

    # Subscribed before anything can publish - a message published to a
    # channel with no subscriber yet is simply lost (GAPS §5.5).
    STATE["ws_relay_task"] = asyncio.create_task(_ws_relay_loop())
    STATE["quote_task"] = asyncio.create_task(_quote_loop())
    STATE["heartbeat_task"] = asyncio.create_task(hub.heartbeat_loop())
    STATE["health_task"] = asyncio.create_task(_health_loop())
    # The mock answers in a fraction of a second; a real feed walks the universe (S-6).
    if getattr(adapter, "name", "mock") != "mock":
        STATE["query_metrics_warm"] = asyncio.create_task(_warm_query_metrics())


async def _shutdown() -> None:
    for name in ("quote_task", "heartbeat_task", "digest_task", "health_task", "ws_relay_task",
                 "query_metrics_warm"):
        task = STATE.get(name)
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    if STATE.get("store"):
        await STATE["store"].close()
    if STATE.get("bus"):
        await STATE["bus"].close()
    reset_store()
    reset_bus()


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    await _startup()
    try:
        yield
    finally:
        await _shutdown()


app = FastAPI(
    title="AlphaDesk", version="0.1.0", description=DISCLAIMER, lifespan=lifespan
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list,   # explicit list, never "*" alongside credentials
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Correlation-Id"],
    expose_headers=["X-Correlation-Id"],
)
app.include_router(auth_routes.router)
app.include_router(notify_routes.router)
app.include_router(decision_routes.router)
app.include_router(filtered_routes.router)

# Contract enforcement. Defined in api/contracts.py and, until now, called by
# nothing - a rate limit that is declared and unenforced reads as a control in
# review and does nothing in production.
app.add_middleware(VersionMiddleware)
app.add_middleware(TimeoutMiddleware)
app.add_middleware(IdempotencyMiddleware, store=IdempotencyStore())
app.add_middleware(RateLimitMiddleware, bus_getter=lambda: STATE.get("bus"))


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Baseline hardening headers on every response (GAPS 4.2)."""
    cid = correlation_id(request)
    request.state.correlation_id = cid

    response = await call_next(request)
    response.headers["X-Correlation-Id"] = cid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return error_response(
        exc.status_code, exc.code, exc.message, exc.extra,
        getattr(request.state, "correlation_id", None),
    )


@app.exception_handler(HTTPException)
@app.exception_handler(StarletteHTTPException)     # unknown routes raise this base class
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    """One envelope for every failure, however it was raised (section 11)."""
    codes = {401: "unauthenticated", 403: "forbidden", 404: "not_found",
             409: "conflict", 429: "rate_limited"}
    return error_response(
        exc.status_code, codes.get(exc.status_code, "error"), str(exc.detail),
        None, getattr(request.state, "correlation_id", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """FastAPI's default answers `{"detail": [...]}`, which bypasses the envelope and
    hands a client (the frontend reads `error.message`) an array where it expects text.
    Names every offending field so a caller can fix the request."""
    fields = [
        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()
    ]
    named = ", ".join(".".join(str(p) for p in f["loc"]) for f in fields)
    return error_response(
        422, "validation_error", f"invalid request: {named}", {"fields": fields},
        getattr(request.state, "correlation_id", None),
    )

adapter = get_adapter(settings.market_adapter, settings.universe_size)

STATE: dict[str, Any] = {
    "last_cycle": None, "running": False, "quotes": {}, "store": None,
    "portfolio": None, "dispatcher": None, "bus": None, "auth": None,
    "identities": None, "preferences": None, "rules": None, "escalations": None,
    "digests": None, "digest_task": None, "query_metrics": None,
    "query_metrics_inflight": None, "query_metrics_warm": None,
    "web_push": None,
}


# --------------------------------------------------------------------- ws hub


# Authenticated, sequenced, replay-capable. The previous in-file hub accepted
# anonymous connections and streamed the same data the REST API guards.
hub = Hub()

# Validates every quote before it can reach an indicator (GAPS D-16 .. D-21).
tick_gate = TickGate()


async def _ws_broadcast(channel: str, payload: Any, user_id: str | None = None) -> None:
    """The only path to `hub.broadcast()` (GAPS §5.5). Same signature, so an
    addressed frame (`user_id` set) still skips the shared replay buffer -
    that guarantee lives in `Hub.broadcast` itself and must survive the trip
    through the bus unchanged.

    Publishing to the bus and relying on this process's own `_ws_relay_loop`
    to deliver it locally - rather than calling `hub.broadcast()` directly -
    is what makes a tick, alert or cycle result produced on one gateway worker
    reach clients connected to any other. Before this, `bus.publish("ad:quotes",
    ...)` had zero subscribers anywhere in the codebase: the publish ran, and
    did nothing, on every tick - the exact "implemented, not wired" failure
    this repo has been burned by before (§0a).
    """
    bus = STATE.get("bus")
    if bus is not None:
        await bus.publish("ad:ws", {"channel": channel, "payload": payload, "user_id": user_id})
    else:
        await hub.broadcast(channel, payload, user_id)


async def _ws_relay_loop() -> None:
    """Subscribe once at startup, before anything can publish (GAPS §5.5).

    In-process, this is what actually delivers a `_ws_broadcast` call to local
    clients - `InProcessBackend.subscribe` is just an `asyncio.Queue`, so this
    loop is required even with no Redis configured, not only as a distributed
    nicety. With Redis, the identical loop runs in every worker, so each
    delivers to its own local clients exactly once - never zero, never twice.
    """
    bus = STATE.get("bus")
    if bus is None:
        return
    try:
        async for msg in bus.subscribe("ad:ws"):
            await hub.broadcast(msg["channel"], msg["payload"], msg.get("user_id"))
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pragma: no cover
        log.exception("ws relay loop stopped: %s", exc)


async def _quote_loop() -> None:
    """Ingest -> validate -> coalesce -> fan out.

    The validation step is the one that was missing: a zero price during a vendor
    outage, a duplicate, or a 60% print between two ticks used to flow straight
    into the indicator engine and out the other side as a recommendation.
    """
    try:
        async for batch in adapter.stream():
            clean = tick_gate.filter(batch)
            if len(clean) < len(batch):
                metrics.inc(
                    "alphadesk_ticks_rejected_total", len(batch) - len(clean),
                    help="Quotes refused by the ingest gate",
                )

            snapshot = {
                q.symbol: {"ltp": q.ltp, "change_pct": q.change_pct, "ts": q.ts.isoformat()}
                for q in clean
            }
            STATE["quotes"] = snapshot
            await _ws_broadcast("quotes", snapshot)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pragma: no cover
        log.exception("quote loop stopped: %s", exc)


async def _health_loop() -> None:
    """Recompute every user's position health on a fixed cadence.

    Before this loop, `svc.health()` only ran inside `GET /api/portfolio` — so
    a stop-loss breach was evaluated exactly when, and only when, that user's
    browser happened to be polling the Portfolio page. Close the tab and a
    CRITICAL alert simply never fires, which contradicts NFR-108 (trigger ->
    delivered in under a second) by however long the tab stays closed.
    """
    svc: PortfolioService = STATE["portfolio"]
    try:
        while True:
            await asyncio.sleep(settings.position_health_poll_seconds)
            try:
                positions = await svc.all()
                by_user: dict[str | None, list] = {}
                for pos in positions:
                    by_user.setdefault(pos.user_id, []).append(pos)

                for user_id, owned in by_user.items():
                    healths = await svc.health(adapter, positions=owned)
                    if not healths:
                        continue
                    await _dispatch(notifier.evaluate_positions(healths))
                    # Desk-wide (paper) positions have no single owner to push
                    # to; per-user books get an addressed frame so an open
                    # Portfolio page updates live instead of on its next poll.
                    if user_id is not None:
                        await _ws_broadcast(
                            "portfolio.health",
                            {"positions": [h.model_dump(mode="json") for h in healths]},
                            user_id=user_id,
                        )
            except Exception as exc:
                log.warning("health loop tick failed: %s", exc)
    except asyncio.CancelledError:
        raise


async def _dispatch(notes) -> None:
    """Deliver notifications through every registered channel."""
    dispatcher: Dispatcher = STATE["dispatcher"]
    store = STATE["store"]
    for note in notes:
        # Recording is bookkeeping; delivery is the point. If the database that would
        # log an alert is the thing that is down, the alert still goes out.
        try:
            await store.save_notification(note, dedup_key=note.trigger_type, state_hash="")
        except Exception as exc:
            log.error("could not record notification %s (delivering anyway): %s", note.id, exc)
        results = await dispatcher.dispatch(note)

        # N-12: a CRITICAL alert nobody received must not simply disappear.
        if note.severity == "CRITICAL" and not any(
            status == "delivered" for status in results.values()
        ):
            escalations = STATE.get("escalations")
            if escalations is not None:
                escalations.record(note.id, "system", note.severity, sorted(results))


# --------------------------------------------------------------------- models


class PositionIn(BaseModel):
    symbol: str
    qty: float
    avg_price: float
    stop_loss: float | None = None
    target: float | None = None


class CorporateActionIn(BaseModel):
    symbol: str
    action_type: str
    ratio_num: float = 1.0
    ratio_den: float = 1.0
    amount: float = 0.0


# --------------------------------------------------------------------- routes


@app.get("/api/system/status")
async def system_status() -> dict:
    store = STATE["store"]
    return {
        "market_status": market_status(),
        "calendar": calendar_status(),
        "llm_enabled": settings.llm_enabled,
        "mode": "full" if settings.llm_enabled else "algo-only",
        "adapter": adapter.name,
        "store": store.kind if store else "none",
        "store_healthy": await store.healthy() if store else False,
        "universe_size": len(adapter.universe()),
        "last_run": STATE["last_cycle"]["run_id"] if STATE["last_cycle"] else None,
        "cache": {
            "backend": STATE["bus"].kind if STATE["bus"] else "none",
            "distributed": bool(STATE["bus"] and STATE["bus"].distributed),
            **(STATE["bus"].stats.snapshot() if STATE["bus"] else {}),
        },
        "websocket": hub.stats(),
        "kill_switch": cycle_mod.KILL_SWITCH.to_dict(),
        "ranker_model": ranker.model_state(),
        "ingest_quality": tick_gate.stats.snapshot(),
        "notifications": notifier.stats(),
        "digests": STATE["digests"].stats() if STATE.get("digests") else {},
        "dead_letter": len(STATE["dispatcher"].dead_letter) if STATE["dispatcher"] else 0,
        "disclaimer": DISCLAIMER,
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/api/analysis/run")
async def trigger_cycle(
    user: Annotated[Any, Depends(requires("analysis:run"))]
) -> dict:
    if STATE["running"]:
        raise HTTPException(409, "a cycle is already running")
    STATE["running"] = True

    async def progress(agent: str, status: str, detail: str) -> None:
        await _ws_broadcast("agent.progress", {"agent": agent, "status": status, "detail": detail})

    new_correlation_id()
    start_trace()
    try:
        with tracer.span("analysis_cycle", universe=settings.universe_size):
            result = await run_cycle(
                adapter, on_progress=progress, store=STATE["store"],
                dossiers=STATE.get("dossiers"),
            )
    finally:
        STATE["running"] = False

    record_cycle(result)
    store = STATE["store"]

    # The analysis is already computed. Losing the database now must not throw it
    # away (it used to: a bare 500 and `last_cycle` never set) - serve it and say
    # plainly that it was not saved.
    persistence: dict[str, Any] = {"saved": True, "error": None}
    try:
        await store.save_run(result)
    except Exception as exc:
        log.error("could not save run %s: %s", result.run_id, exc)
        persistence = {"saved": False, "error": str(exc)}
    result.agent_stats["persistence"] = persistence
    STATE["last_cycle"] = result.model_dump(mode="json")

    try:
        await STATE["portfolio"].track_picks(result.picks)       # FR-508 paper book
    except Exception as exc:
        log.error("could not track picks in the paper book: %s", exc)
        persistence.update(saved=False, error=persistence["error"] or str(exc))
        STATE["last_cycle"]["agent_stats"]["persistence"] = persistence

    await _dispatch(notifier.evaluate_picks(result.picks))
    # A regime nobody measured (data outage) must not read as a regime flip.
    if result.regime is not None:
        await _dispatch(notifier.evaluate_regime(result.regime.value))
    await _ws_broadcast("picks.updated", {"run_id": result.run_id, "count": len(result.picks)})
    return STATE["last_cycle"]



#: Matches the real adapter's own info/statement TTL (`INFO_TTL_SECONDS`): the same number can be
#: no fresher here than at its source, and no staler than a process that never expires it.
QUERY_METRICS_TTL_SECONDS = 6 * 3600.0
_metrics_clock = time.monotonic


async def _query_metrics(universe: list[dict]) -> dict[str, dict]:
    """Everything a themed query can filter on, per symbol.

    Ratios from `fundamentals`, market cap from the statements, and a measured
    six-month return. The last two were the gap: "small companies that perform
    best" parsed perfectly and then filtered on fields nothing supplied, so it
    silently matched nothing.

    Cached per adapter instance — this walks the whole universe, and a preview
    fires while the user is still typing. Every adapter call for every symbol
    used to run sequentially and on the event loop thread: for the real
    (yfinance) adapter that is up to ~500 blocking network calls in a row,
    freezing the whole process for the first themed query or preview after
    startup. Fetched concurrently and off-thread instead.
    """
    cached = STATE.get("query_metrics")
    if cached and cached[0] is adapter and _metrics_clock() - cached[2] < QUERY_METRICS_TTL_SECONDS:
        return cached[1]

    # One walk at a time. Two requests arriving together (or a request arriving while the startup
    # warm-up is still running) share it instead of each paying for the whole universe. Awaited
    # through `shield`, so a caller that times out cancels only its own wait, not the walk.
    loop = asyncio.get_running_loop()
    inflight = STATE.get("query_metrics_inflight")
    if inflight and inflight[0] is adapter and inflight[1] is loop and not inflight[2].done():
        return await asyncio.shield(inflight[2])
    task = loop.create_task(_walk_query_metrics(universe))
    STATE["query_metrics_inflight"] = (adapter, loop, task)
    return await asyncio.shield(task)


async def _walk_query_metrics(universe: list[dict]) -> dict[str, dict]:
    # One batched download for the whole universe before the per-name reads, so each `history()`
    # below is a cache hit rather than its own request (S-7). 400 bars is what the cycle asks for
    # later, so the same download serves it too. Best effort by the adapter's own contract.
    prefetch = getattr(adapter, "prefetch_history", None)
    if prefetch is not None:
        try:
            await asyncio.to_thread(prefetch, [row["symbol"] for row in universe], 400)
        except Exception as exc:
            log.warning("history prefetch failed (%s); reading names one at a time", exc)

    async def _one(symbol: str) -> tuple[str, dict]:
        entry = dict(await asyncio.to_thread(adapter.fundamentals, symbol))

        # Statements cost three downloads per name. Fetch them only for the market cap, and only
        # when the profile call did not already carry one (Yahoo's does; the mock's does not).
        if hasattr(adapter, "financials") and entry.get("market_cap") is None:
            try:
                current = (await asyncio.to_thread(adapter.financials, symbol) or {}).get(
                    "current"
                ) or {}
                if current.get("market_cap") is not None:
                    entry["market_cap"] = float(current["market_cap"])
            except Exception:
                pass

        # When the company first traded (recent-listing queries). Absent when the adapter has no
        # such feed: an unknown date is left unknown, never inferred from how much history exists.
        if hasattr(adapter, "listing_date"):
            try:
                entry["listing_date"] = await asyncio.to_thread(adapter.listing_date, symbol)
            except Exception:
                entry["listing_date"] = None

        # One unit for every market cap the queries and size bands compare: Rs crore. Feeds differ
        # (yfinance: rupees, the mock: crore) and an unconverted value is a 10^7 error.
        if "market_cap" in entry:
            entry["market_cap"] = market_cap_in_crore(adapter, entry["market_cap"])

        has_prices = False
        try:
            frame = await asyncio.to_thread(adapter.history, symbol, 180)
            has_prices = len(frame) > 0
            # Adjusted, like everywhere else: an unadjusted split reads as a
            # -79% "performance" and would sink a healthy company to the bottom
            # of any return-ranked query.
            # An adapter whose actions are dividends only (factor 1.0) says so, and the download
            # is skipped: it could not change the price. Silence means "ask", so a split is never
            # missed on an adapter that has not declared it.
            actions = (
                await asyncio.to_thread(adapter.corporate_actions, symbol)
                if hasattr(adapter, "corporate_actions")
                and getattr(adapter, "CORPORATE_ACTIONS_ADJUST_PRICES", True) else []
            )
            if actions:
                frame, _ = ca_mod.adjust_series(frame, ca_mod.dedupe_actions(actions))
            closes = frame["close"]
            # The last close, for "under 500 rupees". Unknown stays unknown (no entry).
            if len(closes):
                entry["price"] = float(closes.iloc[-1])
            if len(closes) >= 120:
                entry["return_6m"] = float(
                    (closes.iloc[-1] / closes.iloc[-120] - 1) * 100
                )
        except Exception:
            pass

        # The dividend record (dividend queries, H10), from the SERIES only. Unknown stays None; an
        # empty series is "pays nothing" only for a symbol that also has prices (a renamed ticker
        # returns no dividends AND no prices, and is unknown, not a non-payer).
        if hasattr(adapter, "dividends"):
            try:
                payments = await asyncio.to_thread(adapter.dividends, symbol)
            except Exception:
                payments = None
            entry["dividends"] = dividend_mod.record(payments, has_prices=has_prices)

        # Founding year and ownership, quoted from the company's own disclosure (P-10, H14). Absent
        # when the facts were never read; a name without them is "not stated", never a pass.
        facts = STATE.get("company_facts")
        if facts is not None:
            entry.update(facts.fields_for(symbol))
        # Ownership merges DIPAM's list (authoritative for PSU) with the model's reading; each claim
        # keeps its source. Run even with no facts: a symbol on DIPAM's list is a PSU regardless.
        entry.update(merge_ownership(symbol, facts.get(symbol) if facts is not None else None,
                                     STATE.get("psu_list")))

        return symbol, entry

    results = await asyncio.gather(*[_one(row["symbol"]) for row in universe])
    metrics = dict(results)

    STATE["query_metrics"] = (adapter, metrics, _metrics_clock())
    return metrics


async def _warm_query_metrics() -> None:
    """Pay for the first walk at startup, in the background, so the first user does not.

    Never blocks startup and never fails it: a feed that is down at boot just leaves the first
    query to pay, exactly as before.
    """
    try:
        await _query_metrics(adapter.universe())
        log.info("filter metrics warmed for %d names", len(adapter.universe()))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("filter-metrics warm-up failed (%s); the first query will pay for it", exc)


class ThemedQueryIn(BaseModel):
    query: str


@app.post("/api/analysis/themed")
async def themed_analysis(
    body: ThemedQueryIn,
    user: Annotated[Any, Depends(requires("analysis:run"))],
) -> dict:
    """Rank the stocks a query asks for, using the same funnel as everything else.

    "pharma with low debt", "high growth IT under 30 PE". The query only ever
    *selects* which names go in — the screen, the ranking and every gate are
    unchanged, so a themed result is exactly as trustworthy as the main Top 10
    and no more.
    """
    universe = adapter.universe()
    fundamentals = await _query_metrics(universe)
    resolution = themes_mod.understand(body.query, universe, fundamentals)

    # Nothing to rank. Say which filter emptied the list rather than returning
    # an empty page with no explanation.
    if len(resolution.symbols) < themes_mod.ABSOLUTE_MIN:
        return {
            "query": body.query,
            "resolution": resolution.to_dict(),
            "ranked": False,
            "matches": [
                {"symbol": s, "name": name_of(s), "sector": sector_of(s)}
                for s in resolution.symbols
            ],
            "cycle": None,
        }

    # Too few to rank cross-sectionally, but enough to show. Listed with their
    # fundamentals and explicitly not called a Top 10.
    if not resolution.rankable:
        return {
            "query": body.query,
            "resolution": resolution.to_dict(),
            "ranked": False,
            "matches": [
                {
                    "symbol": s, "name": name_of(s), "sector": sector_of(s),
                    "fundamentals": fundamentals.get(s, {}),
                }
                for s in resolution.symbols
            ],
            "cycle": None,
        }

    if STATE["running"]:
        raise HTTPException(409, "a cycle is already running")
    STATE["running"] = True

    new_correlation_id()
    start_trace()
    try:
        with tracer.span("themed_cycle", universe=len(resolution.symbols)):
            result = await run_cycle(
                adapter, store=STATE["store"], symbols=resolution.symbols,
                dossiers=STATE.get("dossiers"),
            )
    finally:
        STATE["running"] = False

    # Deliberately not saved as a run, not tracked in the paper book and not
    # broadcast as "picks.updated". A themed answer is a query result, not the
    # desk's published view, and letting it overwrite the Top 10 would put a
    # user's ad-hoc search into the system's own accuracy record.
    return {
        "query": body.query,
        "resolution": resolution.to_dict(),
        "ranked": True,
        "matches": [],
        "cycle": result.model_dump(mode="json"),
    }


@app.get("/api/analysis/themed/preview")
async def preview_theme(q: str = "") -> dict:
    """What a query resolves to, without running anything.

    Cheap enough to fire while the user is still typing, so they can see the
    filter being understood before committing to a full cycle.
    """
    universe = adapter.universe()
    fundamentals = await _query_metrics(universe)
    return themes_mod.understand(q, universe, fundamentals).to_dict()


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus exposition format (NFR-602)."""
    from fastapi.responses import PlainTextResponse

    ws_stats = hub.stats()
    metrics.gauge("alphadesk_ws_clients", ws_stats["connections"],
                  help="Connected WebSocket clients")
    metrics.gauge("alphadesk_ws_authenticated", ws_stats["authenticated"],
                  help="Authenticated WebSocket clients")
    metrics.gauge("alphadesk_ticks_accepted", tick_gate.stats.accepted,
                  help="Quotes accepted by the ingest gate")
    metrics.gauge(
        "alphadesk_dead_letter_depth",
        len(STATE["dispatcher"].dead_letter) if STATE["dispatcher"] else 0,
        help="Undeliverable CRITICAL notifications",
    )
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")


@app.get("/api/system/metrics")
async def metrics_snapshot(user: CurrentUser) -> dict:
    """Internal counters, latencies and trace statistics.

    Authenticated: these describe the shape of the system - which stages are
    slow, how often the LLM path fails, how many users are connected - and are
    an operator's view, not a public one. The Prometheus `/metrics` scrape
    endpoint is separate and stays open for the collector.
    """
    return {**metrics.snapshot(), "tracing": tracer.stats()}


class KillSwitchIn(BaseModel):
    reason: str


@app.get("/api/system/kill-switch")
async def kill_switch_state(user: CurrentUser) -> dict:
    return cycle_mod.KILL_SWITCH.to_dict()


@app.post("/api/system/kill-switch")
async def engage_kill_switch(body: KillSwitchIn, user: AdminUser) -> dict:
    """Stop publishing new recommendations, now.

    Deliberately not automatic and deliberately sticky: it stays engaged until a
    person clears it, because the situations that warrant a halt are exactly the
    ones where a metric ticking back over the line proves nothing.
    """
    changed = cycle_mod.KILL_SWITCH.engage(f"{body.reason} (by {user.email})")
    log.warning("kill switch engaged by %s: %s", user.email, body.reason)
    return {"changed": changed, **cycle_mod.KILL_SWITCH.to_dict()}


@app.delete("/api/system/kill-switch")
async def clear_kill_switch(user: AdminUser) -> dict:
    changed = cycle_mod.KILL_SWITCH.clear(user.email)
    log.warning("kill switch cleared by %s", user.email)
    return {"changed": changed, **cycle_mod.KILL_SWITCH.to_dict()}


@app.get("/api/system/traces")
async def traces(user: CurrentUser, trace_id: str = "",
                 limit: int = Query(20, ge=1, le=200)) -> dict:
    """O-1: where the time actually went, not just how much of it there was."""
    if trace_id:
        return {"trace_id": trace_id, "waterfall": tracer.waterfall(trace_id)}
    return {"slowest": tracer.slowest(limit), "errors": tracer.errors()[:limit],
            "stats": tracer.stats()}


@app.get("/api/picks/top10")
async def get_picks() -> dict:
    if not STATE["last_cycle"]:
        raise HTTPException(404, "no cycle has run yet - POST /api/analysis/run")
    return STATE["last_cycle"]


@app.get("/api/universe")
async def get_universe(limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
    return adapter.universe()[:limit]


@app.get("/api/search")
async def search_stocks(q: str = "", limit: int = Query(25, ge=1, le=100),
                        sector: str = "all") -> dict:
    """Find a stock by ticker, name, sector or initials.

    Public, like the rest of the market reference data: looking up a listed
    company is not privileged information, and requiring a login to find out
    whether a stock is covered would be a strange gate.
    """
    universe = adapter.universe()
    matches = search_mod.search(universe, q, limit=limit, sector=sector)
    return {
        "query": q,
        "sector": sector,
        "count": len(matches),
        "results": [m.to_dict() for m in matches],
        "sectors": search_mod.sectors(universe),
    }


@app.get("/api/search/suggest")
async def suggest_stocks(q: str = "", limit: int = Query(8, ge=1, le=50)) -> list[str]:
    """Typeahead. Symbols only, kept small enough to fire on every keystroke."""
    return search_mod.suggest(adapter.universe(), q, limit=limit)


@app.get("/api/stocks/{symbol}/related")
async def related_stocks(symbol: str, limit: int = Query(6, ge=1, le=50)) -> dict:
    """What else to look at, split by why it is related.

    Three kinds, reported separately because they mean different things: same
    sector is a category, correlation is a risk fact, and lead-lag is the only
    one that is predictive.
    """
    symbol = symbol.upper()
    universe = adapter.universe()
    if not any(u["symbol"] == symbol for u in universe):
        raise HTTPException(404, f"unknown symbol {symbol}")

    # Peers first, so the correlation is computed over a comparable set rather
    # than the whole universe - 500 columns of daily returns is seconds of work
    # for a page that should answer immediately.
    sector = sector_of(symbol)
    peers = [u["symbol"] for u in universe if u.get("sector") == sector][:40]
    if symbol not in peers:
        peers.append(symbol)

    # Up to 40 peers, each a real network call against the live adapter -
    # fetched concurrently and off the event loop thread instead of one at a
    # time, so this "should answer immediately" page does not serialise 40
    # round-trips and stall every other request meanwhile.
    async def _peer_returns(peer: str) -> tuple[str, object | None]:
        try:
            frame = await asyncio.to_thread(adapter.history, peer, 180)

            # Adjust before correlating, exactly as the cycle does. An
            # unadjusted split is a -79% day, and a single day that large
            # dominates a 120-day correlation completely: measured on the raw
            # tape TCS correlates 0.03 with INFY, and 0.20 once adjusted. The
            # related panel was quietly reporting "nothing is related" for
            # every stock that had a corporate action.
            actions = (
                await asyncio.to_thread(adapter.corporate_actions, peer)
                if hasattr(adapter, "corporate_actions") else []
            )
            if actions:
                frame, _ = ca_mod.adjust_series(frame, ca_mod.dedupe_actions(actions))

            if len(frame) >= 60:
                return peer, frame["close"].pct_change().tail(120).reset_index(drop=True)
        except Exception:
            pass
        return peer, None

    results = await asyncio.gather(*[_peer_returns(peer) for peer in peers])
    returns: dict = {peer: series for peer, series in results if series is not None}

    network = None
    if len(returns) >= 3:
        try:
            network = ll_mod.build_network(pd.DataFrame(returns))
        except Exception as exc:
            log.warning("lead-lag for %s failed: %s", symbol, exc)

    found = search_mod.related(symbol, universe, returns, network, limit=limit)
    return {"symbol": symbol, **found.to_dict()}


@app.get("/api/stocks/{symbol}/candles")
async def candles(symbol: str, days: int = 260) -> dict:
    symbol = symbol.upper()
    # The real (yfinance) adapter makes an actual network call here - run off
    # the event loop thread, or one slow response blocks every other request
    # and every WebSocket tick this process is serving, not just this one.
    try:
        df = await asyncio.to_thread(adapter.history, symbol, days)
    except KeyError:
        raise HTTPException(404, f"unknown symbol {symbol}") from None
    if df.empty:
        raise HTTPException(404, f"no history for {symbol}")
    enriched = ind_mod.compute_all(df)
    return {
        "symbol": symbol,
        "candles": [
            {
                "time": int(ts.timestamp()),
                "open": round(r.open, 2), "high": round(r.high, 2),
                "low": round(r.low, 2), "close": round(r.close, 2), "volume": int(r.volume),
            }
            for ts, r in enriched.iterrows()
        ],
        "overlays": {
            name: [
                {"time": int(ts.timestamp()), "value": round(v, 2)}
                for ts, v in enriched[name].items()
            ]
            for name in ("ema20", "ema50", "ema200")
        },
        "rsi": [
            {"time": int(ts.timestamp()), "value": round(v, 2)}
            for ts, v in enriched["rsi14"].items()
        ],
    }


@app.get("/api/stocks/{symbol}/intraday")
async def intraday_candles(symbol: str, interval: str = "5m", days: int = 5) -> dict:
    """Sub-daily bars — a daily candle only plots once that trading day fully
    closes, so it never shows today's session in progress. This is the "is
    this actually live" view (FR-102's 1m/5m/15m/1h timeframes)."""
    symbol = symbol.upper()
    if not hasattr(adapter, "intraday"):
        raise HTTPException(501, f"{adapter.name} adapter does not offer intraday bars")
    try:
        df = await asyncio.to_thread(adapter.intraday, symbol, interval=interval, days=days)
    except KeyError:
        raise HTTPException(404, f"unknown symbol {symbol}") from None
    if df.empty:
        raise HTTPException(404, f"no intraday history for {symbol}")
    return {
        "symbol": symbol,
        "interval": interval,
        "candles": [
            {
                "time": int(ts.timestamp()),
                "open": round(r.open, 2), "high": round(r.high, 2),
                "low": round(r.low, 2), "close": round(r.close, 2), "volume": int(r.volume),
            }
            for ts, r in df.iterrows()
        ],
    }


@app.get("/api/stocks/{symbol}/price")
async def stock_price(symbol: str) -> dict:
    """Just the last price - for callers (the portfolio "add a holding" form)
    that need to prefill a number, not the full `/detail` payload's history,
    fundamentals and news fetches."""
    symbol = symbol.upper()
    try:
        ltp = await asyncio.to_thread(adapter.last_price, symbol)
    except Exception:
        ltp = None
    if ltp is None:
        raise HTTPException(404, f"no price for {symbol}")
    return {"symbol": symbol, "ltp": ltp}


@app.get("/api/stocks/{symbol}/detail")
async def stock_detail(symbol: str) -> dict:
    symbol = symbol.upper()
    # Five independent reads against the real (yfinance) adapter used to run
    # sequentially, each a blocking network call on the event loop thread -
    # the sum of all five latencies, stalling every other request meanwhile.
    # Concurrent and off-thread: real latency reduction, not just relocation.
    try:
        df, ltp, fundamentals, news, status = await asyncio.gather(
            asyncio.to_thread(adapter.history, symbol, 400),
            asyncio.to_thread(adapter.last_price, symbol),
            asyncio.to_thread(adapter.fundamentals, symbol),
            asyncio.to_thread(adapter.news, symbol),
            asyncio.to_thread(adapter.scrip_status, symbol),
        )
    except KeyError:
        raise HTTPException(404, f"unknown symbol {symbol}") from None
    if df.empty:
        raise HTTPException(404, f"unknown symbol {symbol}")
    enriched = ind_mod.compute_all(df)
    ind = ind_mod.latest_indicator_set(symbol, enriched)
    pick = None
    if STATE["last_cycle"]:
        pick = next((p for p in STATE["last_cycle"]["picks"] if p["symbol"] == symbol), None)
    return {
        "symbol": symbol,
        "name": name_of(symbol),
        "sector": sector_of(symbol),
        "ltp": ltp,
        "indicators": ind.model_dump(mode="json"),
        "patterns": [p.model_dump() for p in pat_mod.detect(enriched)],
        "levels": pat_mod.support_resistance(enriched),
        "fundamentals": fundamentals,
        "news": [
            {**n, "published_at": n["published_at"].isoformat()} for n in news
        ],
        "status": status.model_dump(),
        "recommendation": pick,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/portfolio")
async def portfolio(user: CurrentUser) -> dict:
    """A-3: a user sees only their own book."""
    svc: PortfolioService = STATE["portfolio"]
    # Every read here is scoped to the caller. Without the id these calls
    # return the whole desk's book, which is exactly what they used to do.
    positions = await svc.all(user_id=user.id)
    healths = await svc.health(adapter, positions=positions)
    await _dispatch(notifier.evaluate_positions(healths))

    risk = await svc.risk(adapter, healths)
    await _dispatch(notifier.evaluate_portfolio_risk(risk.warnings))

    # A holding the scorer could not price - delisted, renamed, or added before
    # symbols were validated - is still the user's holding. Dropping it from
    # the response left the header counting three positions above a table of
    # two, with no way to see the third and therefore no way to delete it.
    scored = {h.position_id for h in healths}
    unpriced = [
        {
            "position_id": p.id,
            "symbol": p.symbol,
            "qty": p.qty,
            "avg_price": p.avg_price,
            "reason": "no price history available for this symbol",
        }
        for p in positions
        if p.id not in scored
    ]

    return {
        "positions": [h.model_dump(mode="json") for h in healths],
        "unpriced": unpriced,
        "risk": risk.model_dump(mode="json"),
        "rebalance": svc.rebalance(healths, risk),
        "counts": {
            "total": len(positions),
            "priced": len(healths),
            "unpriced": len(unpriced),
            "paper": sum(1 for p in positions if p.paper),
            "real": sum(1 for p in positions if not p.paper),
        },
    }


@app.post("/api/portfolio/positions")
async def add_position(
    body: PositionIn, user: Annotated[Any, Depends(requires("portfolio:write"))]
) -> dict:
    """Add a holding.

    The symbol is checked against the universe first. Without it a typo was
    accepted with a 200 and then broke every later `/api/portfolio` call with
    a KeyError from the price generator - one bad row hid every good one, and
    there was no way to see or delete it.
    """
    symbol = body.symbol.strip().upper()
    if not any(u["symbol"] == symbol for u in adapter.universe()):
        raise HTTPException(
            404,
            f"{symbol} is not in the covered universe. Use the search box to "
            "find the right ticker.",
        )

    if body.qty <= 0 or body.avg_price <= 0:
        raise HTTPException(400, "quantity and average price must be positive")

    pos = await STATE["portfolio"].add(
        symbol, body.qty, body.avg_price, body.stop_loss, body.target,
        user_id=user.id,
    )
    return pos.model_dump(mode="json")


@app.delete("/api/portfolio/positions/{position_id}")
async def delete_position(
    position_id: str, user: Annotated[Any, Depends(requires("portfolio:write"))]
) -> dict:
    # 404 rather than 403 on someone else's id: a 403 would confirm the
    # position exists and let a caller enumerate other users' holdings.
    if not await STATE["portfolio"].remove(position_id, user_id=user.id):
        raise HTTPException(404, "position not found")
    return {"deleted": position_id}


@app.post("/api/portfolio/corporate-action")
async def apply_corporate_action(
    body: CorporateActionIn, user: Annotated[Any, Depends(requires("portfolio:write"))]
) -> dict:
    """DI-3: adjust holdings on an ex-date so no false stop-loss alert fires."""
    import uuid

    from alphadesk.domain.types import CorporateAction

    action = CorporateAction(
        id=str(uuid.uuid4()), symbol=body.symbol.upper(),
        ex_date=datetime.now(timezone.utc), action_type=body.action_type,
        ratio_num=body.ratio_num, ratio_den=body.ratio_den, amount=body.amount,
    )
    applied = await STATE["portfolio"].apply_corporate_actions(
        [action], user_id=user.id
    )
    return {"applied": applied, "adjustment_factor": action.adjustment_factor}


@app.get("/api/notifications")
async def notifications(user: CurrentUser, limit: int = Query(50, ge=1, le=200)) -> dict:
    store = STATE["store"]
    items = await store.get_notifications(
        unread_only=True, limit=limit, user_id=user.id
    )
    return {
        "items": [n.model_dump(mode="json") for n in items],
        "stats": notifier.stats(),
        "suppressed_recent": notifier.suppressed[-10:],
        "dead_letter": STATE["dispatcher"].dead_letter if STATE["dispatcher"] else [],
    }


@app.post("/api/notifications/{note_id}/read")
async def read_notification(note_id: str, user: CurrentUser) -> dict:
    notifier.mark_read(note_id)
    if not await STATE["store"].mark_notification_read(note_id, user_id=user.id):
        raise HTTPException(404, "notification not found")
    return {"ok": True}


@app.get("/api/notifications/{note_id}/deliveries")
async def notification_deliveries(note_id: str, user: CurrentUser) -> list[dict]:
    """Delivery receipts for one notification.

    Authenticated and owner-scoped: a delivery record names the channel and the
    address it was sent to, so an open endpoint here hands out email addresses
    and push endpoints to anyone who can guess an id.
    """
    store = STATE["store"]
    visible = {n.id for n in await store.get_notifications(
        unread_only=False, limit=1000, user_id=user.id
    )}
    if note_id not in visible:
        raise HTTPException(404, "notification not found")
    return await store.get_deliveries(note_id)


# ------------------------------------------------------------- accuracy & learning


@app.get("/api/accuracy")
async def accuracy(window: int = 90) -> dict:
    """Measured performance and the weights learned from it (FR-602, FR-605)."""
    from datetime import timedelta

    from alphadesk.services.scoring import summarise

    store = STATE["store"]
    since = datetime.now(timezone.utc) - timedelta(days=window)
    outcomes = await store.get_outcomes(since=since)

    return {
        "window_days": window,
        "summary": summarise(outcomes),
        "weights": await store.get_agent_accuracy(),
        "note": (
            "Returns are net of Indian transaction costs and measured against the index. "
            "Past performance does not indicate future results."
        ),
    }


@app.post("/api/accuracy/score")
async def run_scoring(user: Annotated[Any, Depends(requires("analysis:run"))]) -> dict:
    """Evaluate everything due, then relearn weights and write memory."""
    from alphadesk.memory.writer import MemoryWriter
    from alphadesk.services.scoring import OutcomeScorer, WeightLearner

    store = STATE["store"]
    scored = await OutcomeScorer(store, adapter).score_due()
    weights = await WeightLearner(store).recompute()
    memory = await MemoryWriter(store).run()

    metrics.gauge("alphadesk_outcomes_scored", len(scored), help="Outcomes evaluated")
    metrics.gauge("alphadesk_memories", memory["written"], help="Memories written")
    return {"scored": len(scored), "weight_slices": len(weights), "memory": memory}


@app.post("/api/backtest")
async def run_backtest(
    user: CurrentUser, sessions: int = 150, hold: int = 10, step: int = 5
) -> dict:
    """Point-in-time replay of the deterministic funnel (FR-604).

    Authenticated because it is expensive: an unauthenticated caller could
    replay 150 sessions of the whole funnel on demand, which is a denial of
    service that costs the attacker one HTTP request.
    """
    from alphadesk.services.backtest import Backtester

    index = adapter.index_history(400)
    if len(index) < 260:
        raise HTTPException(400, "not enough history to replay")

    start = index.index[max(220, len(index) - sessions)]
    end = index.index[-hold - 1]
    result = await asyncio.to_thread(
        Backtester(adapter, hold_sessions=hold).run, start, end, step
    )
    return {
        "from": str(start.date()), "to": str(end.date()),
        "summary": result.summary(),
        # Whether the factors were predictive at all - a separate question from
        # whether the trades made money, and the more fundamental one.
        "factor_ic": result.factor_ic(horizon_days=hold),
        "trades": [
            {
                "date": str(t.date.date()), "symbol": t.symbol, "entry": t.entry,
                "stop": t.stop, "target": t.target, "return_pct": t.cost_adjusted_return,
                "benchmark_pct": t.benchmark_return, "hit_target": t.hit_target,
                "hit_stop": t.hit_stop, "bars_held": t.bars_held,
            }
            for t in result.trades[:100]
        ],
    }


# ------------------------------------------------------------------- mcp console


@app.get("/api/mcp/servers")
async def mcp_servers() -> dict:
    from alphadesk.mcp_servers.registry import AGENT_PERMISSIONS, catalogue

    return {
        "servers": catalogue(),
        "permissions": {a: sorted(s) for a, s in AGENT_PERMISSIONS.items()},
    }


@app.get("/api/mcp/permissions/{agent}")
async def mcp_permissions(agent: str) -> dict:
    from alphadesk.mcp_servers.registry import SERVERS, PermissionError_, ScopedClient

    try:
        client = ScopedClient(agent)
    except PermissionError_ as exc:
        raise HTTPException(404, str(exc)) from exc

    allowed, blocked = [], []
    for server in SERVERS.values():
        for tool in server.tools:
            # `can()` checks by domain ("technical", "market-data", ...), not by
            # which of the 2 physical servers carries the tool - `server.name`
            # here (e.g. "alphadesk-data") was never a valid domain, so this
            # answered "blocked" for literally every tool regardless of the
            # agent's real permissions.
            ok, reason = client.can(tool.domain, tool.name)
            entry = {"server": server.name, "tool": tool.name, "writes": tool.writes}
            (allowed if ok else blocked).append({**entry, "reason": reason})
    return {"agent": agent, "allowed": allowed, "blocked": blocked}


# ---------------------------------------------------------------------- research


@app.post("/api/stocks/{symbol}/research")
async def research_symbol(
    symbol: str, user: Annotated[Any, Depends(requires("research:run"))]
) -> dict:
    """On-demand deep research (FR-316). Slow lane - never blocks the cycle."""
    from alphadesk.agents.research import NewsDocumentProvider, ResearchAgent

    symbol = symbol.upper()

    with metrics.timer("alphadesk_research_ms", help="Research dossier latency"):
        dossier = await ResearchAgent(NewsDocumentProvider(adapter)).research(symbol, trigger="on_demand")

    STATE.setdefault("dossiers", {})[symbol] = dossier
    await _ws_broadcast("research.ready", {"symbol": symbol, "version": dossier.version})
    return dossier.to_dict()


@app.get("/api/stocks/{symbol}/research")
async def get_research(symbol: str) -> dict:
    dossier = STATE.get("dossiers", {}).get(symbol.upper())
    if dossier is None:
        raise HTTPException(404, "no dossier yet - POST to generate one")
    return dossier.to_dict()


@app.websocket("/ws/stream")
async def stream(ws: WebSocket) -> None:
    """Authenticated stream.

    A client must send {"type":"auth","token":"<bearer>"} inside the auth window
    or the connection is closed. Frames carry a sequence number so a reconnecting
    client can resume, and is told plainly when a gap is too old to fill.
    """
    await hub.serve(ws)

"""The filtered Top 10 endpoint (NEXT_FIXES P-9).

    POST /api/picks/filtered   {"query": "top 10 chemical mid-tier"}
    GET  /api/picks/filtered/{request_id}      (a partial answer, once research finishes)
    GET  /api/research/effect                  (did research help? see services/research_effect)

The route only wires the seams of `services/filtered_top.py` to the real universe, the
cycle in candidate mode, the stored company tags and the research agent. It saves nothing
as a published run, tracks no position and broadcasts no `picks.updated`: a user's filter
is a query result, not the desk's view (P-3). It takes no cycle lock because it writes
nothing a lock would protect (P-6).
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Any, Callable, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from alphadesk.api.deps import ApiError, CurrentUser, requires
from alphadesk.config import settings
from alphadesk.services import query_router, themes
from alphadesk.services.filtered_top import (
    Candidate, Deps, FilteredTop, FilteredTopConfig, RankOutcome, VerdictCache, run_filtered_top,
)
from alphadesk.services import query_reader as qr
from alphadesk.services.size_bands import AmfiSizeBands, default_cutoffs

log = logging.getLogger(__name__)
router = APIRouter(tags=["picks"])

MAX_RUNS_PER_USER = 20      # per user: a busy user must not evict anyone else's results

# Seams the tests replace. QUERY_LLM_FACTORY: default = the real model; None = keyword parser
# only. RESEARCH_AGENT_FACTORY: None = the real ResearchVerdictAgent.
QUERY_LLM_FACTORY: Callable[[], Any] | None | object = qr._DEFAULT
RESEARCH_AGENT_FACTORY: Callable[[], Any] | None = None
VERDICT_CACHE = VerdictCache(ttl_seconds=settings.research_cache_ttl_h * 3600)


class Correction(BaseModel):
    """The user overriding one part of how their query was read."""

    sector: str | None = Field(default=None, max_length=60)
    size: Literal["large", "mid", "small"] | None = None
    drop: list[str] = Field(default_factory=list, max_length=8)


class FilteredIn(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    correct: Correction | None = None


def _app():
    from alphadesk.api import app as app_module

    return app_module


# Yahoo's price history starts in 1996, so an older company shows its first day of data there: such
# a date says "listed by then", not when, and is not passed to research as a verified listing date.
LISTING_DATE_FLOOR = date(1997, 1, 1)


def _verified_facts(symbol: str, sector: str, fundamentals: dict, size_of, facts_index,
                    today: date | None = None) -> dict:
    """What the code holds for a candidate, for research to take as given (H15). Only facts we have:
    an unknown is left out, never sent as a guess."""
    row = fundamentals.get(symbol) or {}
    out: dict[str, Any] = {"sector": sector}
    band = size_of.band_of(symbol) if hasattr(size_of, "band_of") else None
    if band is not None:
        out["size"] = band
        out["size_source"] = size_of.describe().get("label")
    listed = row.get("listing_date")
    if isinstance(listed, date) and listed >= LISTING_DATE_FLOOR:
        out["listing_date"] = listed.isoformat()
        out["listed_years_ago"] = round(((today or date.today()) - listed).days / 365.25, 1)
    founded = row.get("founded_year")
    if founded is not None:
        out["founded_year"] = int(founded)
        if "listing_date" in out and founded <= listed.year:
            out["age_at_listing"] = listed.year - int(founded)
    if row.get("ownership"):
        out["ownership"] = row["ownership"]
        out["ownership_source"] = row.get("ownership_source") or (
            "read from the company's own description; the quote was checked by code")
        out["ownership_claims"] = row.get("ownership_claims") or []
    return out


def _config() -> FilteredTopConfig:
    return FilteredTopConfig(
        target=settings.final_picks, spare=settings.research_batch_spare,
        max_candidates=settings.research_max_candidates,
        time_budget_s=settings.research_time_budget_s,
        concurrency=settings.research_concurrency, min_rankable=themes.MIN_THEME_SIZE,
    )


_WEB_PROVIDER: dict[int, Any] = {}


def _web_provider(adapter):
    """One provider per adapter, so its per-company cache survives across requests."""
    from alphadesk.agents.research_web import WebResearchProvider

    provider = _WEB_PROVIDER.get(id(adapter))
    if provider is None:
        provider = _WEB_PROVIDER[id(adapter)] = WebResearchProvider(adapter)
    return provider


def _research_agent():
    if RESEARCH_AGENT_FACTORY is not None:
        return RESEARCH_AGENT_FACTORY()
    from alphadesk.agents.research_verdict import ResearchVerdictAgent

    return ResearchVerdictAgent(_web_provider(_app().adapter))


async def _build_deps(config: FilteredTopConfig, correct: Correction | None = None) -> Deps:
    from alphadesk.services import cycle

    app = _app()
    state = app.STATE
    adapter = app.adapter
    universe = adapter.universe()
    fundamentals = await app._query_metrics(universe)
    tags = state.get("company_tags")
    tag_index = tags.index() if tags is not None else {}
    tag_vocabulary = tags.vocabulary() if tags is not None else []
    size_of = state.get("size_bands") or AmfiSizeBands(
        default_cutoffs(), {s: m.get("market_cap") for s, m in fundamentals.items()})
    agent = _research_agent()
    store = state["store"]

    async def read(text: str):
        reading = await qr.read_query(text, universe, llm_factory=QUERY_LLM_FACTORY,
                                      tag_vocabulary=tag_vocabulary)
        if correct is not None:
            reading = qr.apply_correction(reading, sector=correct.sector, size=correct.size,
                                          drop=tuple(correct.drop))
        return reading

    async def resolve(reading):
        return await qr.resolve_reading(reading, universe, fundamentals, size_of, tag_index)

    async def closest(reading):
        return await qr.closest_matches(reading, universe, fundamentals, size_of, tag_index)

    # What the router may assume exists. Built from this run's real data, never from a wish list.
    numeric = {f for m in fundamentals.values() for f, v in m.items() if isinstance(v, (int, float))}
    available = {"sector"} | numeric
    reasons: dict[str, str] = {}
    if getattr(size_of, "available", False):
        available.add("size_cutoffs")
    else:
        reasons["size_cutoffs"] = (getattr(size_of, "unavailable_reason", None)
                                   or "no market-cap classification is available")
    if any((m or {}).get("listing_date") is not None for m in fundamentals.values()):
        available.add("listing_date")
    else:
        reasons["listing_date"] = "the data feed does not provide listing dates"
    # The dividend series (H10). The adapter's method is the capability; a feed without it cannot
    # say who pays, and "unknown" must never be read as "pays nothing".
    if hasattr(adapter, "dividends"):
        available.add("dividends")
    else:
        reasons["dividends"] = "the data feed does not provide dividend history"
    if tag_index:
        available.add("company_tags")
    else:
        reasons["company_tags"] = "no industry tags on file (company tagging has not run)"
    data = query_router.DataAvailability(frozenset(available), reasons)

    def route(reading):
        return query_router.route(reading.plan, data)

    async def rank(symbols: list[str], pipeline=None) -> RankOutcome:
        result = await cycle.run_cycle(
            adapter, store=store, symbols=symbols, dossiers=state.get("dossiers"),
            candidate_limit=config.max_candidates, pipeline=pipeline, tags=tag_index,
        )
        candidates = [
            Candidate(
                symbol=q["symbol"], name=q["name"], sector=q["sector"], algo_rank=q["algo_rank"],
                probability=q["probability"], action=q["action"], conviction=q["conviction"],
                reason=q["reason"], blocked_by=q["blocked_by"], levels=q["levels"],
                flags=q.get("flags", []), profile_score=q.get("profile_score"),
                profile_flag=q.get("profile_flag"),
                profile_contributions=q.get("profile_contributions", []),
                profile_rank=q.get("profile_rank"), rank_range=q.get("rank_range"),
                verified=_verified_facts(q["symbol"], q["sector"], fundamentals, size_of,
                                         state.get("company_facts")),
            )
            for q in result.ranked_queue
        ]
        note = result.degraded_reason if (result.degraded and not candidates) else ""
        return RankOutcome(candidates=candidates, unrankable=result.unranked, note=note or "",
                           trace=result.profile_trace)

    async def research(candidate: Candidate, reading):
        # The pipeline is a pure function of the reading, so this is the same pipeline the ranking
        # used; its questions come from the concepts the query named (beginner, startup...).
        questions = route(reading).research_questions
        return await agent.judge(candidate, reading.read_as, questions=questions)

    async def save(rows: list[dict]) -> None:
        try:
            await store.save_research_verdicts(rows)
        except Exception as exc:               # recording is bookkeeping; the answer still goes out
            log.error("could not store %d research verdicts: %s", len(rows), exc)

    def extras(reading) -> dict:
        # What the reading can be corrected to: only real sectors, so a correction never searches
        # for something that does not exist.
        out: dict = {"options": {"sectors": sorted({u["sector"] for u in universe}),
                                 "sizes": ["large", "mid", "small"]}}
        # Every answer that used a size band says which list it came from and how old it is.
        if reading.filters.size and hasattr(size_of, "describe"):
            out["size_bands"] = size_of.describe()
        return out

    return Deps(read=read, resolve=resolve, closest=closest, rank=rank, research=research,
                cache=VERDICT_CACHE, save_verdicts=save, extras=extras,
                route=route, rank_pipeline=rank)


async def rehydrate_cache(store, cache: VerdictCache | None = None, now: datetime | None = None) -> int:
    """Refill the verdict cache from stored verdicts (called at startup). Never raises: an
    unreachable store just means a cold cache."""
    target = VERDICT_CACHE if cache is None else cache
    when = now or datetime.now(timezone.utc)
    try:
        rows = await store.get_research_verdicts(since=when - timedelta(seconds=target.ttl))
    except Exception as exc:
        log.warning("could not rehydrate the verdict cache (%s): starting cold", exc)
        return 0
    loaded = target.rehydrate(rows, now=when)
    if loaded:
        log.info("rehydrated %d research verdict(s) from the store", loaded)
    return loaded


async def _finish(run: FilteredTop) -> None:
    try:
        await run.resume()
    except Exception as exc:
        log.error("background research for %s failed: %s", run.request_id, exc)
    # Addressed to the owner: an unaddressed frame reaches every connected user. The payload is
    # only a pointer - the result itself is fetched through the ownership check.
    await _app()._ws_broadcast(
        "research.ready", {"request_id": run.request_id, "kind": "filtered"}, user_id=run.owner,
    )


@router.post("/api/picks/filtered")
async def filtered_top(
    body: FilteredIn, user: Annotated[Any, Depends(requires("analysis:run"))]
) -> dict:
    """Read the query, rank every eligible name, research with backfill. Always answers."""
    state = _app().STATE
    config = _config()
    if body.correct and body.correct.sector:
        known = {u["sector"] for u in _app().adapter.universe()}
        if body.correct.sector not in known:
            raise ApiError(422, "validation_error", f"unknown sector {body.correct.sector!r}")
    run = await run_filtered_top(body.query, await _build_deps(config, body.correct), config)
    run.owner = user.id

    by_user: dict = state.setdefault("filtered_runs", {})
    runs: OrderedDict = by_user.setdefault(user.id, OrderedDict())
    runs[run.request_id] = run
    while len(runs) > MAX_RUNS_PER_USER:
        runs.popitem(last=False)

    if run.status == "partial":
        task = asyncio.create_task(_finish(run))
        tasks: set = state.setdefault("filtered_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    return run.to_dict()


@router.get("/api/picks/filtered/{request_id}")
async def filtered_top_result(request_id: str, user: CurrentUser) -> dict:
    run = _app().STATE.get("filtered_runs", {}).get(user.id, {}).get(request_id)
    # Someone else's result reads as missing, not forbidden: a 403 would confirm the id exists.
    if run is None or run.owner != user.id:
        raise ApiError(404, "not_found", "no filtered result with that id (it may have expired)")
    return run.to_dict()


@router.get("/api/research/effect")
async def research_effect(user: CurrentUser) -> dict:
    """Have research verdicts, once matured, predicted anything? Says so when it cannot tell."""
    from alphadesk.services.research_effect import research_effect_report

    app = _app()
    return await research_effect_report(app.STATE["store"], app.adapter)

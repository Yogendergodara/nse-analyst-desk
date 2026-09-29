"""The verdict cache survives a restart (G8).

Every research verdict is stored, but the cache that saves a repeat query from re-researching was
in-process only: after a restart the same question made every model and web call again, on a rate
limited free key and a 1,000-search-a-month quota. Rehydrating it at startup from the stored
verdicts closes that. What is rehydrated must be exactly what was cached: fresh, real (not
'unavailable', not a cached replay), and complete (its cited sources included).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from alphadesk.agents.research_verdict import Concern, Verdict
from alphadesk.data.store import MemoryStore
from alphadesk.services.filtered_top import VerdictCache

NOW = datetime(2026, 9, 29, 12, 0, tzinfo=timezone.utc)
TTL = 24 * 3600


def _verdict(symbol="SRF", verdict="flag", **kw):
    return Verdict(
        symbol=symbol, verdict=verdict, summary="s",
        concerns=[Concern("Margins fell", ["d1"])], model="m", prompt_version="v1",
        sources=[{"id": "d1", "source": "screener.in", "title": "t", "url": "https://x/1"}], **kw,
    )


def _row(symbol="SRF", verdict=None, age_hours=1.0, reading="chem|", cached=False, payload="auto"):
    verdict = verdict or _verdict(symbol)
    return {
        "request_id": "r1", "symbol": symbol, "algo_rank": 1, "probability": 0.6,
        "action": "WATCH", "verdict": verdict.verdict, "summary": verdict.summary,
        "concerns": [], "uncited": [], "model": "m", "prompt_version": "v1", "reading": reading,
        "reading_text": "Chemicals", "cached": cached,
        "decided_at": (NOW - timedelta(hours=age_hours)).isoformat(),
        "payload": verdict.to_dict() if payload == "auto" else payload,
    }


def _load(rows, ttl=TTL, cache=None):
    cache = cache or VerdictCache(ttl_seconds=ttl)
    return cache, cache.rehydrate(rows, now=NOW)


def test_a_fresh_stored_verdict_is_served_from_the_cache_with_its_sources():
    cache, n = _load([_row()])
    hit = cache.get("SRF", "chem|")
    assert n == 1 and hit is not None
    assert hit.verdict == "flag" and hit.concerns[0].cites == ["d1"]
    assert hit.sources[0]["url"] == "https://x/1", "a citation must still resolve after a restart"


def test_an_expired_verdict_is_not_rehydrated():
    """It would have been a miss in the running process too."""
    cache, n = _load([_row(age_hours=25)])
    assert n == 0 and cache.get("SRF", "chem|") is None


def test_the_remaining_lifetime_is_the_original_lifetime_not_a_fresh_one():
    """A verdict 23 hours old must not get another 24 hours."""
    cache, _ = _load([_row(age_hours=23)])
    assert cache.get("SRF", "chem|") is not None
    cache._clock = lambda base=cache._clock: base() + 2 * 3600
    assert cache.get("SRF", "chem|") is None


def test_unavailable_verdicts_are_never_rehydrated():
    unavailable = _verdict("X", "unavailable")
    cache, n = _load([_row("X", unavailable)])
    assert n == 0 and cache.get("X", "chem|") is None


def test_a_cached_replay_row_is_not_a_new_judgement():
    cache, n = _load([_row(cached=True)])
    assert n == 0


def test_the_same_stock_under_two_questions_stays_two_entries():
    a = _verdict("SRF", "approve")
    b = _verdict("SRF", "flag")
    cache, n = _load([_row("SRF", a, reading="chem|"), _row("SRF", b, reading="chem|mid")])
    assert n == 2
    assert cache.get("SRF", "chem|").verdict == "approve"
    assert cache.get("SRF", "chem|mid").verdict == "flag"


def test_the_newest_verdict_wins_when_a_question_was_researched_twice():
    old, new = _verdict("SRF", "approve"), _verdict("SRF", "flag")
    cache, _ = _load([_row("SRF", new, age_hours=1), _row("SRF", old, age_hours=10)])
    assert cache.get("SRF", "chem|").verdict == "flag"


def test_corrupt_or_missing_payloads_are_skipped_not_fatal():
    rows = [_row("A", payload=None), _row("B", payload={"verdict": "banana"}),
            _row("C", payload="not a dict"), _row("D")]
    cache, n = _load(rows)
    assert n == 1 and cache.get("D", "chem|") is not None


def test_rehydrating_twice_does_not_double_count():
    cache, first = _load([_row()])
    _, second = _load([_row()], cache=cache)
    assert first == 1 and second == 1 and len(cache._items) == 1


def test_a_store_that_is_down_at_startup_leaves_an_empty_cache():
    import alphadesk.api.filtered_routes as routes

    class Down(MemoryStore):
        async def get_research_verdicts(self, since=None):
            raise ConnectionError("db down")

    cache = VerdictCache(ttl_seconds=TTL)
    assert asyncio.run(routes.rehydrate_cache(Down(), cache=cache, now=NOW)) == 0


def test_the_verdict_round_trips_through_its_dict_form():
    v = _verdict(matches_query=False, downgraded_from="reject", algo_view="weighed the rank")
    again = Verdict.from_dict(v.to_dict(), symbol="SRF")
    assert again == Verdict.from_dict(again.to_dict(), symbol="SRF")
    assert (again.verdict, again.matches_query, again.downgraded_from, again.algo_view,
            again.sources) == ("flag", False, "reject", "weighed the rank", v.sources)


def test_startup_rehydrates_the_cache(monkeypatch):
    """The wiring: a rehydrate nobody calls at startup is the failure this repo keeps hitting.
    (Its own module: it starts a second app lifecycle, which re-initialises the in-memory users.)"""
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    import alphadesk.api.filtered_routes as routes
    from alphadesk.adapters.mock_nse import get_adapter

    called = []

    async def spy(store, **kw):
        called.append(store)
        return 0

    monkeypatch.setattr(routes, "rehydrate_cache", spy)
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app):
        pass
    assert called, "startup never rehydrated the verdict cache"

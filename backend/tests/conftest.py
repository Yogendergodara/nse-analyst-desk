"""Test-wide setup.

**The suite must not depend on what happens to be running on this machine.**

It did. `settings.database_url` defaults to `localhost:5433`, and the API tests
build a `TestClient`, which starts the app, which calls `get_store(...)` with
that default. With no database running, `get_store` fell back to the in-process
store and everything passed. Start the compose stack and 33 tests failed —
registrations from a previous run were still in Postgres, so `register` hit a
unique constraint and every test that needed a fresh user broke.

Both outcomes are wrong for the same reason: whether the suite passes was
decided by a container the tests know nothing about.

So the default here is the in-process store, for every test, always.
`tests/test_store.py` already opts in to Postgres explicitly through
`DATABASE_URL`, which is the right shape — a test that wants a real database
should say so.

To exercise the Postgres path deliberately:

    ALPHADESK_TEST_POSTGRES=1 DATABASE_URL=postgresql://... pytest tests/
"""

from __future__ import annotations

import os

import pytest

from alphadesk.config import settings
from alphadesk.data.store import reset_store


def _postgres_requested() -> bool:
    return os.environ.get("ALPHADESK_TEST_POSTGRES", "").lower() in {"1", "true", "yes"}


def _live_llm_requested() -> bool:
    return os.environ.get("ALPHADESK_TEST_LIVE_LLM", "").lower() in {"1", "true", "yes"}


def _live_adapter_requested() -> bool:
    return os.environ.get("ALPHADESK_TEST_LIVE_ADAPTER", "").lower() in {"1", "true", "yes"}


# `alphadesk.api.app` builds its module-level `adapter = get_adapter(...)` as a
# bare import-time statement, not inside a function - so by the time any
# autouse *fixture* below would run, several test files (anything doing
# `import alphadesk.api.app`) have already been collected and already
# constructed a real `YFinanceNSEAdapter` if a real `.env` on this machine
# carries `MARKET_ADAPTER=yfinance`. That made test collection itself fire real
# HTTP calls to Yahoo Finance - caught here running `test_mcp.py`, which has
# nothing to do with market data, logging `$TATAMOTORS.NS: No data found`.
# A fixture can't preempt an import-time side effect; this has to be a bare
# module-level statement in `conftest.py`, which pytest loads before it
# collects any `test_*.py` file.
if not _live_adapter_requested():
    settings.market_adapter = "mock"


@pytest.fixture(scope="session", autouse=True)
def _isolate_from_live_llm_providers():
    """The same problem the store fixture below exists for, one layer up.

    A real `.env` with a real `LLM_PROVIDER`/API key makes the *whole suite*
    depend on a container the tests know nothing about - here, a live network
    call to whichever LLM provider is configured. `test_cycle_wiring.py` never
    intended to hit `api.mistral.ai` for real; it did the moment this machine's
    `.env` carried a working `MISTRAL_API_KEY`, which turned a normally-instant
    offline test into one that blocks on the network, absorbs the provider's
    rate limit, and can fail outright on a transient 403 or a model that didn't
    return valid JSON - exactly what happened here.

    `test_llm_providers.py` is unaffected: it builds its own isolated
    `Settings(_env_file=None, ...)` and monkeypatches the module directly
    rather than reading the process-wide singleton this fixture touches.
    """
    if _live_llm_requested():
        yield
        return

    from alphadesk.agents.base import reset_llm_client

    fields = (
        "llm_provider", "analyst_llm_provider", "chief_llm_provider",
        "llm_fallback_provider", "anthropic_api_key", "gemini_api_key",
        "groq_api_key", "mistral_api_key", "openrouter_api_key",
    )
    original = {f: getattr(settings, f) for f in fields}

    settings.llm_provider = ""
    settings.analyst_llm_provider = ""
    settings.chief_llm_provider = ""
    settings.llm_fallback_provider = ""
    settings.anthropic_api_key = ""
    settings.gemini_api_key = ""
    settings.groq_api_key = ""
    settings.mistral_api_key = ""
    settings.openrouter_api_key = ""
    reset_llm_client()
    try:
        yield
    finally:
        for f, v in original.items():
            setattr(settings, f, v)
        reset_llm_client()


@pytest.fixture(autouse=True)
def _no_real_backoff_sleeps(monkeypatch):
    """A rate-limited test provider must not really wait 2 s and 6 s."""
    from alphadesk.agents import base

    async def _instant(seconds):
        return None

    monkeypatch.setattr(base, "_sleep", _instant)
    yield


@pytest.fixture(scope="session", autouse=True)
def _isolate_from_local_services():
    """Point the app at nothing, so it uses the in-process store and cache.

    Session-scoped: the store is a module-level singleton, so this has to be
    set before the first `TestClient` starts the app.
    """
    if _postgres_requested():
        yield
        return

    original_db = settings.database_url
    original_redis = getattr(settings, "redis_url", None)

    settings.database_url = ""
    if original_redis is not None:
        settings.redis_url = ""

    reset_store()
    try:
        yield
    finally:
        settings.database_url = original_db
        if original_redis is not None:
            settings.redis_url = original_redis
        reset_store()

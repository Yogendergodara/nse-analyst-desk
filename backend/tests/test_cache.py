"""Cache, pub/sub and rate-limit tests (GAPS §5.5).

Runs against the in-process backend always, and against Redis when REDIS_URL
points at a live server — skipped with a visible reason otherwise, so a green
suite never implies the Redis path was exercised.
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from alphadesk.data.cache import (
    Bus, InProcessBackend, RedisBackend, cache_key, candle_bucket, get_bus, reset_bus,
)


async def _bus(kind: str) -> Bus:
    if kind == "memory":
        return Bus(InProcessBackend())

    url = os.environ.get("REDIS_URL")
    if not url:
        pytest.skip("REDIS_URL not set - the Redis path was not exercised")
    backend = RedisBackend(url)
    try:
        await backend.connect()
    except Exception as exc:
        pytest.skip(f"Redis unreachable ({exc}) - path not exercised")
    # Redis keeps state between tests (the in-process backend does not), so a key left by an earlier
    # test would turn this test's first call into a cache hit. Remove only the keys these tests own.
    for pattern in ("ad:cache:t.*", "ad:test:*"):
        async for key in backend.client.scan_iter(match=pattern):
            await backend.client.delete(key)
    return Bus(backend)


BACKENDS = ["memory", "redis"]


@pytest.fixture(autouse=True)
def _reset():
    reset_bus()
    yield
    reset_bus()


# ------------------------------------------------------------------ keys


def test_cache_keys_are_stable_for_the_same_arguments():
    a = cache_key("technical.get_indicators", {"symbol": "TCS"})
    b = cache_key("technical.get_indicators", {"symbol": "TCS"})
    assert a == b


def test_argument_order_does_not_change_the_key():
    a = cache_key("t", {"symbol": "TCS", "tf": "1d"})
    b = cache_key("t", {"tf": "1d", "symbol": "TCS"})
    assert a == b


def test_different_arguments_produce_different_keys():
    assert cache_key("t", {"symbol": "TCS"}) != cache_key("t", {"symbol": "INFY"})


def test_the_key_rolls_with_the_candle_bucket():
    """A cached answer must not outlive the candle it was computed in.

    Pinned to a bucket boundary rather than wall-clock: reading time.time()
    here makes the test fail whenever it runs near the end of a minute.
    """
    start = 1_800_000_000.0          # exactly on a 60s boundary
    assert candle_bucket(start, 60) == candle_bucket(start + 10, 60)
    assert candle_bucket(start, 60) == candle_bucket(start + 59, 60)
    assert candle_bucket(start, 60) != candle_bucket(start + 60, 60)
    assert candle_bucket(start, 60) != candle_bucket(start + 61, 60)


# ------------------------------------------------------------------ cache


@pytest.mark.parametrize("kind", BACKENDS)
async def test_values_round_trip(kind):
    bus = await _bus(kind)
    try:
        await bus.set_json("ad:test:k1", {"rsi": 61.2}, ttl=30)
        assert (await bus.get_json("ad:test:k1"))["rsi"] == 61.2
    finally:
        await bus.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_a_missing_key_is_a_miss_not_an_error(kind):
    bus = await _bus(kind)
    try:
        assert await bus.get_json("ad:test:absent") is None
        assert bus.stats.misses >= 1
    finally:
        await bus.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_read_through_computes_once_then_serves_from_cache(kind):
    bus = await _bus(kind)
    calls = {"n": 0}

    def produce():
        calls["n"] += 1
        return {"value": 42}

    try:
        first = await bus.cached("t.tool", {"symbol": "TCS"}, produce)
        second = await bus.cached("t.tool", {"symbol": "TCS"}, produce)

        assert first["value"] == second["value"] == 42
        assert calls["n"] == 1, "the producer must run once"
        assert second["cache_hit"] is True
        assert bus.stats.hit_rate > 0
    finally:
        await bus.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_different_arguments_do_not_share_a_cache_entry(kind):
    bus = await _bus(kind)
    calls = {"n": 0}

    def produce():
        calls["n"] += 1
        return {"n": calls["n"]}

    try:
        await bus.cached("t.tool", {"symbol": "TCS"}, produce)
        await bus.cached("t.tool", {"symbol": "INFY"}, produce)
        assert calls["n"] == 2
    finally:
        await bus.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_an_async_producer_is_awaited(kind):
    bus = await _bus(kind)

    async def produce():
        await asyncio.sleep(0)
        return {"async": True}

    try:
        assert (await bus.cached("t.async", {}, produce))["async"] is True
    finally:
        await bus.close()


async def test_expired_entries_are_not_served():
    bus = Bus(InProcessBackend())
    await bus.set_json("ad:test:short", {"v": 1}, ttl=0)
    await asyncio.sleep(0.01)
    assert await bus.get_json("ad:test:short") is None


async def test_corrupt_cache_content_is_discarded_not_raised():
    bus = Bus(InProcessBackend())
    await bus.backend.set("ad:test:bad", "{not json", 30)
    assert await bus.get_json("ad:test:bad") is None


async def test_invalidate_removes_an_entry():
    bus = Bus(InProcessBackend())
    await bus.cached("t.tool", {"symbol": "TCS"}, lambda: {"v": 1})
    await bus.invalidate("t.tool", {"symbol": "TCS"})

    calls = {"n": 0}

    def produce():
        calls["n"] += 1
        return {"v": 2}

    await bus.cached("t.tool", {"symbol": "TCS"}, produce)
    assert calls["n"] == 1


# ------------------------------------------------------------------ pub/sub


@pytest.mark.parametrize("kind", BACKENDS)
async def test_a_subscriber_receives_a_published_message(kind):
    bus = await _bus(kind)
    received: list = []

    async def listen():
        async for message in bus.subscribe("ad:test:quotes"):
            received.append(message)
            break

    try:
        task = asyncio.create_task(listen())
        await asyncio.sleep(0.05)
        await bus.publish("ad:test:quotes", {"symbol": "TCS", "ltp": 3500.0})
        await asyncio.wait_for(task, timeout=2.0)

        assert received and received[0]["symbol"] == "TCS"
    finally:
        await bus.close()


async def test_every_subscriber_receives_the_message():
    """Fan-out is the point: two gateways must both see the tick."""
    bus = Bus(InProcessBackend())
    seen: list[str] = []

    async def listen(name: str):
        async for _ in bus.subscribe("ad:test:fanout"):
            seen.append(name)
            break

    a = asyncio.create_task(listen("a"))
    b = asyncio.create_task(listen("b"))
    await asyncio.sleep(0.05)
    delivered = await bus.publish("ad:test:fanout", {"x": 1})
    await asyncio.wait_for(asyncio.gather(a, b), timeout=2.0)

    assert delivered == 2
    assert set(seen) == {"a", "b"}


async def test_publishing_with_no_subscribers_is_harmless():
    bus = Bus(InProcessBackend())
    assert await bus.publish("ad:test:nobody", {"x": 1}) == 0


# ------------------------------------------------------------ rate limiting


@pytest.mark.parametrize("kind", BACKENDS)
async def test_the_limiter_permits_up_to_the_limit_then_refuses(kind):
    bus = await _bus(kind)
    resource = f"test:{time.time()}"
    try:
        allowed = [await bus.allow(resource, limit=3, window_s=5) for _ in range(5)]
        assert allowed[:3] == [True, True, True]
        assert allowed[3:] == [False, False]
        assert bus.stats.rate_limited == 2
    finally:
        await bus.close()


async def test_the_window_slides():
    bus = Bus(InProcessBackend())
    assert await bus.allow("slide", limit=1, window_s=0.05)
    assert not await bus.allow("slide", limit=1, window_s=0.05)
    await asyncio.sleep(0.06)
    assert await bus.allow("slide", limit=1, window_s=0.05)


async def test_a_backend_failure_fails_open_rather_than_500ing_every_request():
    """Seen for real: a `redis.exceptions.TimeoutError` from the backend was
    uncaught, so it propagated through `Bus.allow` into `RateLimitMiddleware`
    and 500'd whatever request happened to be in flight - a transient Redis
    hiccup took down every endpoint, not just the rate-limited one. FR-705:
    a dead vendor degrades one thing, never the platform."""

    class _BrokenBackend:
        async def allow(self, *a, **kw):
            raise TimeoutError("Timeout reading from redis:6379")

    bus = Bus(_BrokenBackend())
    assert await bus.allow("anything", limit=1, window_s=5) is True


async def test_resources_are_limited_independently():
    bus = Bus(InProcessBackend())
    assert await bus.allow("vendor_a", limit=1, window_s=5)
    assert await bus.allow("vendor_b", limit=1, window_s=5)
    assert not await bus.allow("vendor_a", limit=1, window_s=5)


async def test_wait_for_slot_returns_once_capacity_frees_up():
    bus = Bus(InProcessBackend())
    await bus.allow("wait", limit=1, window_s=0.1)
    assert await bus.wait_for_slot("wait", limit=1, window_s=0.1, timeout=1.0)


async def test_wait_for_slot_gives_up_rather_than_hanging():
    bus = Bus(InProcessBackend())
    await bus.allow("busy", limit=1, window_s=10)
    started = time.time()
    assert not await bus.wait_for_slot("busy", limit=1, window_s=10, timeout=0.2)
    assert time.time() - started < 1.0


# ------------------------------------------------------------ degradation


async def test_an_unreachable_redis_degrades_to_in_process():
    bus = await get_bus("redis://127.0.0.1:1/0")
    assert bus.kind == "memory"
    assert not bus.distributed, "callers must be able to tell it is not shared"
    await bus.set_json("k", {"v": 1})
    assert (await bus.get_json("k"))["v"] == 1


async def test_no_url_uses_the_in_process_backend():
    assert (await get_bus(None)).kind == "memory"


async def test_the_bus_is_a_singleton_per_process():
    assert await get_bus(None) is await get_bus(None)


async def test_stats_are_reported():
    bus = Bus(InProcessBackend())
    await bus.cached("t", {}, lambda: {"v": 1})
    await bus.cached("t", {}, lambda: {"v": 1})
    await bus.publish("c", {"x": 1})

    snapshot = bus.stats.snapshot()
    assert snapshot["hits"] == 1 and snapshot["misses"] == 1
    assert snapshot["hit_rate"] == 0.5
    assert snapshot["published"] == 1

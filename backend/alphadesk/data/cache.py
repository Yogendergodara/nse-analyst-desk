"""Redis: hot cache, pub/sub and distributed rate limiting (GAPS D-25 / §5.5).

Redis was in `docker-compose.yml` and named throughout the spec, with **zero
references in the codebase**. Quotes lived in a process dictionary, which meant
the WebSocket hub could never run more than one process: a second gateway would
serve a different snapshot, and a cycle running on one worker would be invisible
to clients connected to another.

Three jobs, all of which fall apart without shared state:

  cache        tool results keyed by (tool, args, candle bucket). Within a
               candle nothing changes, so a repeat call is free.
  pub/sub      quotes and alerts fan out across gateways rather than within one.
  rate limit   a token bucket that is shared, so N workers cannot each spend the
               vendor's full quota.

Every one degrades to an in-process implementation when Redis is unreachable,
so the platform still runs — single-process, and honest about it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

log = logging.getLogger(__name__)

DEFAULT_TTL_S = 60


def candle_bucket(now: float | None = None, seconds: int = 60) -> int:
    """Cache key component: results are stable within a candle."""
    return int((now or time.time()) // seconds)


def cache_key(tool: str, args: dict | None = None, bucket_seconds: int = 60) -> str:
    payload = json.dumps(args or {}, sort_keys=True, default=str)
    digest = hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:12]
    return f"ad:cache:{tool}:{digest}:{candle_bucket(seconds=bucket_seconds)}"


# ===========================================================================
# Backends
# ===========================================================================


class InProcessBackend:
    """Fallback. Correct for one process, useless across several - by design,
    so that a missing Redis is a visible limitation rather than a silent bug."""

    kind = "memory"

    def __init__(self) -> None:
        self._values: dict[str, tuple[float, str]] = {}
        self._channels: dict[str, list[asyncio.Queue]] = defaultdict(list)
        self._buckets: dict[str, deque] = defaultdict(deque)
        self.hits = 0
        self.misses = 0

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def healthy(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        entry = self._values.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires, value = entry
        if expires < time.time():
            self._values.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return value

    async def set(self, key: str, value: str, ttl: int = DEFAULT_TTL_S) -> None:
        self._values[key] = (time.time() + ttl, value)

    async def delete(self, key: str) -> None:
        self._values.pop(key, None)

    async def publish(self, channel: str, message: str) -> int:
        queues = self._channels.get(channel, [])
        for queue in queues:
            queue.put_nowait(message)
        return len(queues)

    async def subscribe(self, channel: str) -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue()
        self._channels[channel].append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._channels[channel].remove(queue)

    def clear_rate_limits(self) -> None:
        """Drop every limiter bucket. Test-support only."""
        self._buckets.clear()

    async def allow(self, key: str, limit: int, window_s: float) -> bool:
        now = time.time()
        bucket = self._buckets[key]
        while bucket and now - bucket[0] > window_s:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(now)
        return True


class RedisBackend:
    """Real shared state."""

    kind = "redis"

    def __init__(self, url: str) -> None:
        self.url = url
        self.client: Any = None
        self.hits = 0
        self.misses = 0

    async def connect(self) -> None:
        import redis.asyncio as redis

        self.client = redis.from_url(self.url, decode_responses=True)
        await self.client.ping()

    async def close(self) -> None:
        if self.client:
            await self.client.aclose()
            self.client = None

    async def healthy(self) -> bool:
        try:
            return bool(self.client and await self.client.ping())
        except Exception:
            return False

    async def get(self, key: str) -> str | None:
        value = await self.client.get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    async def set(self, key: str, value: str, ttl: int = DEFAULT_TTL_S) -> None:
        await self.client.set(key, value, ex=ttl)

    async def delete(self, key: str) -> None:
        await self.client.delete(key)

    async def publish(self, channel: str, message: str) -> int:
        return int(await self.client.publish(channel, message))

    async def subscribe(self, channel: str) -> AsyncIterator[str]:
        pubsub = self.client.pubsub()
        await pubsub.subscribe(channel)
        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    yield message["data"]
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()

    async def allow(self, key: str, limit: int, window_s: float) -> bool:
        """Sliding window via a sorted set, evaluated atomically in Lua.

        Read-then-write in Python would let N workers each see room under the
        limit at the same instant and all proceed.
        """
        script = """
        local key, now, window, limit = KEYS[1], tonumber(ARGV[1]),
                                        tonumber(ARGV[2]), tonumber(ARGV[3])
        redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
        local used = redis.call('ZCARD', key)
        if used < limit then
            redis.call('ZADD', key, now, now .. ':' .. math.random())
            redis.call('EXPIRE', key, math.ceil(window))
            return 1
        end
        return 0
        """
        now = time.time()
        result = await self.client.eval(script, 1, key, now, window_s, limit)
        return bool(result)


# ===========================================================================
# Facade
# ===========================================================================


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    published: int = 0
    rate_limited: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def snapshot(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "hit_rate": self.hit_rate,
                "published": self.published, "rate_limited": self.rate_limited}


@dataclass
class Bus:
    """One object for cache, pub/sub and rate limiting."""

    backend: Any
    stats: CacheStats = field(default_factory=CacheStats)

    @property
    def kind(self) -> str:
        return self.backend.kind

    @property
    def distributed(self) -> bool:
        """False means one process only - callers may want to warn."""
        return self.backend.kind == "redis"

    async def close(self) -> None:
        await self.backend.close()

    async def healthy(self) -> bool:
        return await self.backend.healthy()

    # ------------------------------------------------------------------ cache

    async def get_json(self, key: str) -> Any | None:
        raw = await self.backend.get(key)
        if raw is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            await self.backend.delete(key)
            return None

    async def set_json(self, key: str, value: Any, ttl: int = DEFAULT_TTL_S) -> None:
        await self.backend.set(key, json.dumps(value, default=str), ttl)

    async def cached(
        self, tool: str, args: dict, producer: Callable, ttl: int = DEFAULT_TTL_S,
        bucket_seconds: int = 60,
    ) -> Any:
        """Read-through cache keyed by candle bucket.

        Within a candle the answer cannot change, so a repeat call is free —
        which is what keeps the analyst fan-out inside its latency budget.
        """
        key = cache_key(tool, args, bucket_seconds)
        hit = await self.get_json(key)
        if hit is not None:
            if isinstance(hit, dict):
                hit["cache_hit"] = True
            return hit

        result = producer()
        if asyncio.iscoroutine(result):
            result = await result
        await self.set_json(key, result, ttl)
        return result

    async def invalidate(self, tool: str, args: dict | None = None) -> None:
        await self.backend.delete(cache_key(tool, args))

    # ---------------------------------------------------------------- pub/sub

    async def publish(self, channel: str, payload: Any) -> int:
        self.stats.published += 1
        return await self.backend.publish(channel, json.dumps(payload, default=str))

    async def subscribe(self, channel: str) -> AsyncIterator[Any]:
        async for raw in self.backend.subscribe(channel):
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                log.warning("undecodable message on %s", channel)

    # ------------------------------------------------------------ rate limit

    async def allow(self, resource: str, limit: int, window_s: float = 1.0) -> bool:
        try:
            ok = await self.backend.allow(f"ad:rl:{resource}", limit, window_s)
        except Exception as exc:
            # Seen for real: a transient `redis.exceptions.TimeoutError` here
            # was uncaught, so it propagated straight through
            # `RateLimitMiddleware` and 500'd whatever request happened to be
            # in flight - a Redis hiccup took down the entire API, on every
            # endpoint, not just the rate-limited one. FR-705's rule ("a dead
            # vendor degrades one agent, never the platform") applies here too:
            # fail open rather than let the cache layer become a single point
            # of failure. The trade-off is honest, not free - a sustained Redis
            # outage means cost controls (FR-510) are briefly unenforced - but
            # that is a smaller failure than the whole app going down.
            log.warning("rate limiter backend unavailable, failing open: %s", exc)
            return True
        if not ok:
            self.stats.rate_limited += 1
        return ok

    def clear_rate_limits(self) -> None:
        """Reset the limiter. Only the in-memory backend supports this; against
        Redis the buckets are shared state and clearing them is not our call."""
        clear = getattr(self.backend, "clear_rate_limits", None)
        if clear is not None:
            clear()

    async def wait_for_slot(
        self, resource: str, limit: int, window_s: float = 1.0, timeout: float = 5.0
    ) -> bool:
        """Block until the limiter allows a call, or give up.

        Vendor quotas are per-key, not per-process: without a shared limiter,
        four workers each politely staying under the limit still get the whole
        deployment banned.
        """
        deadline = time.time() + timeout
        delay = 0.02
        while time.time() < deadline:
            if await self.allow(resource, limit, window_s):
                return True
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.25)
        return False


_bus: Bus | None = None


async def get_bus(url: str | None = None, force_memory: bool = False) -> Bus:
    """Redis when reachable, in-process otherwise. Degrading is supported."""
    global _bus
    if _bus is not None:
        return _bus

    if url and not force_memory:
        backend = RedisBackend(url)
        try:
            await backend.connect()
            if await backend.healthy():
                _bus = Bus(backend)
                log.info("cache/bus backend: redis")
                return _bus
            await backend.close()
        except Exception as exc:
            log.warning("redis unreachable (%s) - falling back to in-process", exc)

    _bus = Bus(InProcessBackend())
    log.warning(
        "cache/bus is in-process: quotes, alerts and rate limits are NOT shared "
        "across workers, so this deployment is single-process only"
    )
    return _bus


def reset_bus() -> None:
    global _bus
    _bus = None

"""API contracts: pagination, versioning, idempotency, rate limits (GAPS §11).

The error envelope and correlation IDs already existed. What was missing was
everything that makes an API safe to build a client against:

  * a list endpoint that returns everything, forever, until one day it doesn't
  * no way to retry a POST without risking a duplicate
  * no version, so any change is a breaking change
  * no per-endpoint limits, so one client can exhaust the vendor quota for all

Cursor pagination rather than offset: with `LIMIT/OFFSET` a row inserted during
paging shifts every later page, so a client silently skips records. Cursors are
anchored to a row, so concurrent writes cannot make a page lie.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

T = TypeVar("T")

API_VERSION = "2026-09-01"          # date-based, like a changelog entry
SUPPORTED_VERSIONS = ["2026-09-01"]
DEPRECATED_VERSIONS: dict[str, str] = {}      # version -> sunset date

MAX_PAGE_SIZE = 200
DEFAULT_PAGE_SIZE = 50
IDEMPOTENCY_TTL = timedelta(hours=24)


# ===========================================================================
# Pagination
# ===========================================================================


class Cursor(BaseModel):
    """Opaque to clients, ordered internally."""

    ts: str
    id: str

    def encode(self) -> str:
        return base64.urlsafe_b64encode(
            json.dumps({"ts": self.ts, "id": self.id}).encode()
        ).decode().rstrip("=")

    @classmethod
    def decode(cls, raw: str) -> Cursor | None:
        try:
            padded = raw + "=" * (-len(raw) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded))
            return cls(ts=payload["ts"], id=payload["id"])
        except Exception:
            return None          # a malformed cursor starts from the beginning


class PageParams(BaseModel):
    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    cursor: str | None = None
    order: str = Field(default="desc", pattern="^(asc|desc)$")

    @property
    def decoded(self) -> Cursor | None:
        return Cursor.decode(self.cursor) if self.cursor else None


@dataclass
class Page(Generic[T]):
    items: list[T]
    next_cursor: str | None = None
    has_more: bool = False
    total: int | None = None        # only when cheap to compute

    def to_dict(self, serialiser=None) -> dict:
        serialise = serialiser or (lambda x: x)
        return {
            "items": [serialise(i) for i in self.items],
            "pagination": {
                "next_cursor": self.next_cursor,
                "has_more": self.has_more,
                "count": len(self.items),
                "total": self.total,
            },
        }


def paginate(
    rows: list[Any], params: PageParams, ts_key: str = "created_at", id_key: str = "id"
) -> Page:
    """Cursor pagination over an ordered list.

    Fetches one extra row to determine `has_more` without a second count query.
    """
    def _key(row: Any) -> tuple[str, str]:
        get = row.get if isinstance(row, dict) else lambda k, d=None: getattr(row, k, d)
        return str(get(ts_key, "")), str(get(id_key, ""))

    ordered = sorted(rows, key=_key, reverse=(params.order == "desc"))

    cursor = params.decoded
    if cursor is not None:
        anchor = (cursor.ts, cursor.id)
        ordered = [
            r for r in ordered
            if (_key(r) < anchor if params.order == "desc" else _key(r) > anchor)
        ]

    window = ordered[: params.limit + 1]
    has_more = len(window) > params.limit
    items = window[: params.limit]

    next_cursor = None
    if has_more and items:
        ts, row_id = _key(items[-1])
        next_cursor = Cursor(ts=ts, id=row_id).encode()

    return Page(items=items, next_cursor=next_cursor, has_more=has_more)


# ===========================================================================
# Filtering and sorting
# ===========================================================================

ALLOWED_FILTERS: dict[str, set[str]] = {
    "notifications": {"severity", "trigger_type", "symbol", "read"},
    "picks": {"action", "sector", "horizon"},
    "positions": {"symbol", "verdict", "paper"},
    "recommendations": {"symbol", "action", "regime"},
}

ALLOWED_SORTS: dict[str, set[str]] = {
    "notifications": {"created_at", "severity"},
    "picks": {"rank", "conviction", "ml_probability"},
    "positions": {"health_score", "pnl_pct", "symbol"},
    "recommendations": {"created_at", "conviction"},
}


class FilterError(ValueError):
    pass


def parse_filters(resource: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Allow-list, never pass-through.

    Forwarding arbitrary query parameters into a store call is how a filter
    parameter becomes an injection surface.
    """
    allowed = ALLOWED_FILTERS.get(resource, set())
    unknown = [k for k in raw if k not in allowed and raw[k] is not None]
    if unknown:
        raise FilterError(
            f"unknown filter(s) for {resource}: {', '.join(sorted(unknown))}. "
            f"allowed: {', '.join(sorted(allowed))}"
        )
    return {k: v for k, v in raw.items() if v is not None}


def parse_sort(resource: str, field_name: str | None) -> str | None:
    if field_name is None:
        return None
    allowed = ALLOWED_SORTS.get(resource, set())
    stripped = field_name.lstrip("-")
    if stripped not in allowed:
        raise FilterError(
            f"cannot sort {resource} by {stripped!r}. allowed: {', '.join(sorted(allowed))}"
        )
    return field_name


def apply_filters(rows: list[Any], filters: dict[str, Any]) -> list[Any]:
    def matches(row: Any) -> bool:
        get = row.get if isinstance(row, dict) else lambda k, d=None: getattr(row, k, d)
        return all(str(get(k, "")).lower() == str(v).lower() for k, v in filters.items())

    return [r for r in rows if matches(r)]


# ===========================================================================
# Idempotency
# ===========================================================================


@dataclass
class IdempotencyRecord:
    key: str
    request_hash: str
    status_code: int
    response: Any
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def expired(self, now: datetime | None = None) -> bool:
        return (now or datetime.now(timezone.utc)) - self.created_at > IDEMPOTENCY_TTL


class IdempotencyConflict(Exception):
    """The same key was reused with a different body — always a client bug."""


class IdempotencyStore:
    """Makes a retried POST safe.

    Without this, a client that times out and retries creating a position ends
    up holding two. The request body is hashed alongside the key so that reusing
    a key for a *different* request is rejected rather than silently returning
    the wrong cached response.
    """

    def __init__(self, max_entries: int = 10_000) -> None:
        self._records: dict[str, IdempotencyRecord] = {}
        self.max_entries = max_entries
        self.hits = 0
        self.conflicts = 0

    @staticmethod
    def hash_request(method: str, path: str, body: Any) -> str:
        payload = json.dumps(
            {"method": method.upper(), "path": path, "body": body},
            sort_keys=True, default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def lookup(self, key: str, request_hash: str,
               now: datetime | None = None) -> IdempotencyRecord | None:
        record = self._records.get(key)
        if record is None:
            return None
        if record.expired(now):
            self._records.pop(key, None)
            return None
        if record.request_hash != request_hash:
            self.conflicts += 1
            raise IdempotencyConflict(
                f"idempotency key {key!r} was already used for a different request"
            )
        self.hits += 1
        return record

    def store(self, key: str, request_hash: str, status_code: int,
              response: Any) -> IdempotencyRecord:
        if len(self._records) >= self.max_entries:
            oldest = sorted(self._records.values(), key=lambda r: r.created_at)
            for record in oldest[: self.max_entries // 10]:
                self._records.pop(record.key, None)

        record = IdempotencyRecord(key, request_hash, status_code, response)
        self._records[key] = record
        return record

    def purge_expired(self, now: datetime | None = None) -> int:
        stale = [k for k, r in self._records.items() if r.expired(now)]
        for key in stale:
            self._records.pop(key, None)
        return len(stale)

    def stats(self) -> dict:
        return {"stored": len(self._records), "hits": self.hits,
                "conflicts": self.conflicts}


# ===========================================================================
# Rate limiting
# ===========================================================================


@dataclass(frozen=True)
class RateLimit:
    requests: int
    window_seconds: float
    scope: str = "user"          # user | ip | global

    @property
    def description(self) -> str:
        return f"{self.requests} per {self.window_seconds:.0f}s per {self.scope}"


# Costs differ by orders of magnitude, so one global limit is either too tight
# for reads or far too loose for a full analysis cycle.
ENDPOINT_LIMITS: dict[str, RateLimit] = {
    "POST /api/analysis/run": RateLimit(30, 3600),       # a full LLM cycle
    # A cycle over a sector; the filtered one also spends a model call per researched name.
    # Policy bounds (no user data to tune them on yet), not fitted numbers.
    "POST /api/analysis/themed": RateLimit(30, 3600),
    "POST /api/picks/filtered": RateLimit(20, 3600),
    "POST /api/stocks/*/research": RateLimit(20, 3600),  # slow lane, expensive
    "POST /api/backtest": RateLimit(10, 3600),
    "POST /api/accuracy/score": RateLimit(12, 3600),
    "POST /api/auth/login": RateLimit(10, 300, scope="ip"),          # credential stuffing
    "POST /api/auth/register": RateLimit(5, 3600, scope="ip"),
    "POST /api/auth/password/reset-request": RateLimit(5, 3600, scope="ip"),
    "POST /api/portfolio/positions": RateLimit(120, 3600),
    "GET /api/*": RateLimit(600, 60),
    "*": RateLimit(300, 60),
}


def limit_for(method: str, path: str) -> RateLimit:
    """Most specific match wins; wildcards are a fallback, not a default."""
    exact = f"{method.upper()} {path}"
    if exact in ENDPOINT_LIMITS:
        return ENDPOINT_LIMITS[exact]

    for pattern, limit in ENDPOINT_LIMITS.items():
        if "*" not in pattern:
            continue
        pattern_method, _, pattern_path = pattern.partition(" ")
        if pattern == "*":
            continue
        if pattern_method not in (method.upper(), "*"):
            continue
        prefix, _, suffix = pattern_path.partition("*")
        if path.startswith(prefix) and path.endswith(suffix):
            return limit

    return ENDPOINT_LIMITS["*"]


def rate_limit_headers(limit: RateLimit, remaining: int, reset_at: float) -> dict[str, str]:
    """Standard headers so a client can back off before being refused."""
    return {
        "X-RateLimit-Limit": str(limit.requests),
        "X-RateLimit-Remaining": str(max(0, remaining)),
        "X-RateLimit-Reset": str(int(reset_at)),
        "X-RateLimit-Policy": limit.description,
    }


def retry_after_seconds(reset_at: float, now: float | None = None) -> int:
    return max(1, int(reset_at - (now or time.time())))


# ===========================================================================
# Versioning
# ===========================================================================


class VersionError(ValueError):
    pass


def negotiate_version(requested: str | None) -> tuple[str, str | None]:
    """Return (version, deprecation_warning).

    Date-based versions: a client pins the date it was written against, and a
    later server keeps honouring it until an announced sunset.
    """
    if requested is None:
        return API_VERSION, None

    if requested not in SUPPORTED_VERSIONS and requested not in DEPRECATED_VERSIONS:
        raise VersionError(
            f"API version {requested!r} is not supported. "
            f"supported: {', '.join(SUPPORTED_VERSIONS)}"
        )

    if requested in DEPRECATED_VERSIONS:
        sunset = DEPRECATED_VERSIONS[requested]
        return requested, (
            f"API version {requested} is deprecated and will stop working on {sunset}. "
            f"migrate to {API_VERSION}."
        )

    return requested, None


def version_headers(version: str, deprecation: str | None = None) -> dict[str, str]:
    headers = {"X-API-Version": version, "X-API-Latest": API_VERSION}
    if deprecation:
        headers["Deprecation"] = "true"
        headers["Warning"] = f'299 - "{deprecation}"'
    return headers


# ===========================================================================
# Timeouts
# ===========================================================================

ENDPOINT_TIMEOUTS: dict[str, float] = {
    # Measured 2026-09-29 on real data: a full cycle is ~24 s without the model, more with
    # it. The old 30 s figure was never enforced; enforced, it would have killed real runs.
    "POST /api/analysis/run": 120.0,
    "POST /api/analysis/themed": 120.0,
    "POST /api/stocks/*/research": 150.0,       # slow lane by design
    "POST /api/backtest": 120.0,
    "POST /api/accuracy/score": 60.0,
    "*": 15.0,
}


# The filtered route may legitimately run for the research budget, then finish the batch in
# flight, after ranking a sector and reading the query. Its timeout is derived from the budget so
# the two cannot drift apart: a fixed number below the budget would cut off the very mechanism
# built to answer within it.
FILTERED_HEADROOM_S = 90.0


def _filtered_timeout() -> float:
    from alphadesk.config import settings

    return float(settings.research_time_budget_s) + FILTERED_HEADROOM_S


DYNAMIC_TIMEOUTS = {"POST /api/picks/filtered": _filtered_timeout}


def timeout_for(method: str, path: str) -> float:
    exact = f"{method.upper()} {path}"
    if exact in DYNAMIC_TIMEOUTS:
        return DYNAMIC_TIMEOUTS[exact]()
    if exact in ENDPOINT_TIMEOUTS:
        return ENDPOINT_TIMEOUTS[exact]
    for pattern, seconds in ENDPOINT_TIMEOUTS.items():
        if "*" in pattern and pattern != "*":
            pattern_method, _, pattern_path = pattern.partition(" ")
            prefix, _, suffix = pattern_path.partition("*")
            if pattern_method == method.upper() and path.startswith(prefix) \
                    and path.endswith(suffix):
                return seconds
    return ENDPOINT_TIMEOUTS["*"]

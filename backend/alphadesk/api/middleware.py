"""Request middleware wiring the API contracts into the live app.

`api/contracts.py` defined rate limits, idempotency and versioning and nothing
called them. A limit that is defined and unenforced is worse than no limit at
all: it reads as a control in review and does nothing in production.

This module is the thing that actually runs on every request.
"""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from alphadesk.api.contracts import (
    IdempotencyConflict, IdempotencyStore, VersionError, limit_for, timeout_for,
    negotiate_version, rate_limit_headers, retry_after_seconds, version_headers,
)

log = logging.getLogger(__name__)

# Routes that must never be rate-limited away: health checks and metrics are how
# you find out the system is in trouble.
EXEMPT_PATHS = {"/metrics", "/api/system/status", "/docs", "/openapi.json", "/redoc"}

IDEMPOTENT_METHODS = {"POST", "PATCH", "DELETE"}


def _identify(request: Request) -> str | None:
    """Who is making this call, for a user-scoped limit.

    The route's auth dependency has not run yet - middleware is strictly
    outside it - so the bearer token has to be resolved here. Without this every
    per-user quota silently degrades to per-IP, and one person in a shared
    office exhausts the analysis budget for everyone behind that NAT.

    A bad token is not rejected here: that is the route's job, and answering
    401 from the limiter would change which error the caller sees.
    """
    cached = getattr(request.state, "user_id", None)
    if cached:
        return cached

    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None

    from alphadesk.api.deps import get_auth_service
    from alphadesk.security.auth import AuthError

    try:
        user_id = get_auth_service().current_user(token).id
    except (AuthError, RuntimeError, LookupError):
        return None

    request.state.user_id = user_id
    return user_id


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-endpoint limits, scoped by user or IP.

    Backed by the shared bus so N workers cannot each grant a client the full
    quota — the whole reason the limiter lives in Redis rather than a dict.
    """

    def __init__(self, app, bus_getter=None) -> None:
        super().__init__(app)
        self.bus_getter = bus_getter

    async def dispatch(self, request: Request, call_next):
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        bus = self.bus_getter() if self.bus_getter else None
        if bus is None:
            return await call_next(request)

        limit = limit_for(request.method, request.url.path)

        if limit.scope == "ip":
            identity = request.client.host if request.client else "unknown"
        else:
            identity = _identify(request) or (
                request.client.host if request.client else "anonymous"
            )

        resource = f"{request.method}:{request.url.path}:{identity}"
        allowed = await bus.allow(resource, limit.requests, limit.window_seconds)
        reset_at = time.time() + limit.window_seconds

        if not allowed:
            retry_after = retry_after_seconds(reset_at)
            log.info("rate limit hit: %s by %s", resource, identity)
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "rate_limited",
                        "message": f"rate limit exceeded: {limit.description}",
                        "detail": {"retry_after_seconds": retry_after},
                        "correlation_id": getattr(request.state, "correlation_id", None),
                    }
                },
                headers={
                    **rate_limit_headers(limit, 0, reset_at),
                    "Retry-After": str(retry_after),
                },
            )

        response = await call_next(request)
        for key, value in rate_limit_headers(limit, limit.requests, reset_at).items():
            response.headers.setdefault(key, value)
        return response


class TimeoutMiddleware:
    """Cuts a request off at its endpoint's timeout: cancels the handler, answers 504.

    `timeout_for()` and the table behind it existed and nothing called them, so no endpoint had a
    timeout at all: a hung vendor call held a worker for as long as the vendor liked.

    Pure ASGI rather than `BaseHTTPMiddleware`, deliberately: that base class runs the rest of the
    stack in a separate task, so a `wait_for` around it returns 504 to the client while the handler
    keeps running and keeps burning the worker - a timeout that only hides the slowness. Awaiting
    the app directly means the timeout really cancels it.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        limit = timeout_for(scope["method"], scope["path"])
        started = False

        async def guarded_send(message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await asyncio.wait_for(self.app(scope, receive, guarded_send), timeout=limit)
        except asyncio.TimeoutError:
            log.warning("timeout: %s %s exceeded %.2fs", scope["method"], scope["path"], limit)
            if started:
                return          # a response is already on the wire; it cannot be replaced
            response = JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "code": "timeout",
                        "message": f"the request took longer than its {limit:g}s limit",
                        "detail": {"timeout_seconds": limit},
                        "correlation_id": (scope.get("state") or {}).get("correlation_id"),
                    }
                },
            )
            await response(scope, receive, send)


class IdempotencyMiddleware(BaseHTTPMiddleware):
    """Makes a retried POST safe.

    Without this a client that times out and retries creating a position ends up
    holding two, and the second one looks exactly like a deliberate trade.
    """

    def __init__(self, app, store: IdempotencyStore | None = None) -> None:
        super().__init__(app)
        self.store = store or IdempotencyStore()

    async def dispatch(self, request: Request, call_next):
        key = request.headers.get("Idempotency-Key")
        if not key or request.method not in IDEMPOTENT_METHODS:
            return await call_next(request)

        body = await request.body()
        request_hash = self.store.hash_request(
            request.method, request.url.path, body.decode("utf-8", "replace")
        )

        try:
            cached = self.store.lookup(key, request_hash)
        except IdempotencyConflict as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "error": {
                        "code": "idempotency_conflict", "message": str(exc),
                        "detail": None,
                        "correlation_id": getattr(request.state, "correlation_id", None),
                    }
                },
            )

        if cached is not None:
            return JSONResponse(
                status_code=cached.status_code, content=cached.response,
                headers={"Idempotent-Replay": "true"},
            )

        response = await call_next(request)

        # Only successful mutations are worth replaying; a 500 should be retried
        # for real, not served back from cache.
        if 200 <= response.status_code < 300:
            payload = b""
            async for chunk in response.body_iterator:
                payload += chunk

            import json

            try:
                decoded = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError):
                decoded = None

            if decoded is not None:
                self.store.store(key, request_hash, response.status_code, decoded)

            return JSONResponse(
                status_code=response.status_code, content=decoded,
                headers=dict(response.headers),
            )

        return response


class VersionMiddleware(BaseHTTPMiddleware):
    """Honours `X-API-Version` and warns on a deprecated one."""

    async def dispatch(self, request: Request, call_next):
        requested = request.headers.get("X-API-Version")
        try:
            version, deprecation = negotiate_version(requested)
        except VersionError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": "unsupported_version", "message": str(exc),
                        "detail": None,
                        "correlation_id": getattr(request.state, "correlation_id", None),
                    }
                },
            )

        request.state.api_version = version
        response = await call_next(request)
        for key, value in version_headers(version, deprecation).items():
            response.headers[key] = value
        return response

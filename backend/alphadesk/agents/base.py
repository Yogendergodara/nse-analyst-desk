"""LLM client wrapper with the guarantees the spec demands.

- structured JSON output, schema-validated
- hard per-call timeout with real cancellation (ORCH-1)
- model fallback ladder (ORCH-6)
- prompt-cache-friendly ordering: static instructions first, volatile pack last (ORCH-7)
- graceful absence: with no API key the whole platform runs in algo-only mode

**One client, several providers.** Anthropic keeps its native SDK path — it is
the only one of these that supports Anthropic's prompt-caching header, and that
is a real cost saving on the byte-identical system prompt sent every call.
Gemini, Groq, Mistral and OpenRouter all expose an OpenAI-compatible
`/chat/completions` endpoint, so one generic HTTP path serves all four rather
than four bespoke SDKs. Adding a fifth provider that speaks the same shape is a
row in `_OPENAI_COMPATIBLE`, not a new client.

Whichever path runs, the contract callers see is identical:
`complete_json(system=, user=, model=, ...) -> (dict, latency_ms)`. Nothing in
`agents/analysts.py`, `chief.py`, `critic.py` or `research.py` knows or cares
which provider answered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx

from alphadesk.agents.contracts import CircuitBreaker
from alphadesk.config import settings

log = logging.getLogger(__name__)

try:  # optional dependency at runtime
    from anthropic import AsyncAnthropic
except Exception:  # pragma: no cover
    AsyncAnthropic = None  # type: ignore


# Seconds to wait before each retry of a rate-limited call (a 429, or an error body saying so).
# Short and bounded: a free tier recovers in seconds, and an outage must still fail fast (the
# circuit breaker counts the eventual failure).
RATE_LIMIT_BACKOFF: tuple[float, ...] = (2.0, 6.0)

# An error body that means "try again shortly" rather than "this request is wrong". OpenRouter
# relays the model host's own errors in the same shape ("Upstream error from Nvidia: Service
# temporarily overloaded"), so the words matter as much as the code.
TRANSIENT_CODES = {429, 502, 503, 504}
TRANSIENT_WORDS = ("rate", "overload", "temporar", "try again", "capacity")


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


class LLMUnavailable(RuntimeError):
    pass


#: Providers that speak OpenAI's `/chat/completions` shape. Each entry is the
#: API base URL and the Settings field holding its key.
_OPENAI_COMPATIBLE: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_field": "gemini_api_key",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_field": "groq_api_key",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "key_field": "mistral_api_key",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_field": "openrouter_api_key",
    },
}


class LLMClient:
    """Resolves `settings.llm_provider` to a working backend, or to none.

    Every other file in `agents/` calls `get_llm().complete_json(...)` without
    knowing which of these two modes is live — that is deliberate, and it is
    what makes adding a provider a config change instead of a call-site change.

    A second, different provider (`settings.llm_fallback_provider`) can be
    configured to try only after the primary provider *and* its own
    `fallback_model` both fail — the case this exists for is the primary
    hitting a rate limit (a free-tier Mistral key, say), not a typo. It never
    substitutes for getting the primary provider right: `enabled` still
    reflects the primary alone, so a client with no primary key stays
    "disabled" even with a fallback provider configured.
    """

    def __init__(
        self, transport: httpx.BaseTransport | None = None, provider: str | None = None,
    ) -> None:
        self._client = None
        self._mode: str | None = None
        self._http_base: str | None = None
        self._http_key: str | None = None
        # Test-only seam: a `httpx.MockTransport` here makes the OpenAI-
        # compatible path testable without a socket, the same way `YahooClient`
        # is isolated in the yfinance adapter. `None` in production means
        # httpx's real transport.
        self._transport = transport

        # `provider` lets `get_llm(role=...)` build a client bound to one
        # role's provider (settings.analyst_llm_provider / chief_llm_provider)
        # rather than always the desk-wide default.
        self._provider = provider or settings.llm_provider

        resolved = self._resolve(self._provider)
        if resolved is not None:
            self._mode, self._client, self._http_base, self._http_key = resolved

        self._fallback: tuple[str, Any, str | None, str | None] | None = None
        fallback_provider = settings.llm_fallback_provider
        if fallback_provider and fallback_provider != self._provider:
            self._fallback = self._resolve(fallback_provider)

        # AG-5: without this, a dead provider is retried by every analyst on
        # every symbol, every cycle - the deadline is spent entirely on calls
        # that were never going to succeed. One breaker per provider, since
        # that is the actual failure domain: an outage affects every role
        # sharing that provider, not one agent's calls specifically.
        self._breaker = CircuitBreaker(name=f"llm:{self._provider}")

    def _resolve(
        self, provider: str
    ) -> tuple[str, Any, str | None, str | None] | None:
        """One provider's key -> (mode, client, http_base, http_key), or None."""
        if provider == "anthropic":
            if settings.anthropic_api_key.strip() and AsyncAnthropic is not None:
                client = AsyncAnthropic(api_key=settings.anthropic_api_key)
                return "anthropic", client, None, None
            return None

        compat = _OPENAI_COMPATIBLE.get(provider)
        if compat is not None:
            key = getattr(settings, compat["key_field"], "").strip()
            if key:
                return "openai_compat", None, compat["base_url"], key
        return None

    @property
    def enabled(self) -> bool:
        return self._mode is not None

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int = 1200,
        timeout: float | None = None,
        temperature: float = 0.2,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Return (parsed_json, latency_ms). Raises LLMUnavailable if unusable.

        `reasoning_effort` ("low" / "medium" / "high") is sent only to gpt-oss models, which spend
        most of their token budget thinking before they write the JSON: a plain extraction (tag a
        company, read a query) measured 107 tokens at "low" against 800-2,300 unset. Other models
        and providers never see the field."""
        if not self.enabled:
            provider = getattr(self, "_provider", settings.llm_provider)
            raise LLMUnavailable(f"no usable key for provider={provider!r}")

        # AG-5: fail fast while the provider is known-down, rather than every
        # analyst on every symbol paying its own timeout to rediscover that.
        breaker = getattr(self, "_breaker", None)
        if breaker is not None:
            allowed, reason = breaker.allows()
            if not allowed:
                raise LLMUnavailable(reason)

        timeout = timeout or settings.agent_timeout_seconds
        # The fallback model is expected to belong to the same provider as the
        # primary — that is a config responsibility, not something this client
        # can check, since model-id spelling differs by provider.
        # `getattr` throughout: tests build a bare client with
        # `LLMClient.__new__` and set only the attributes each test needs.
        primary_client = getattr(self, "_client", None)
        ladder: list[tuple[str, Any, str | None, str | None, str]] = [
            (self._mode, primary_client, self._http_base, self._http_key, model),
        ]
        if settings.fallback_model:
            ladder.append(
                (self._mode, primary_client, self._http_base, self._http_key,
                 settings.fallback_model)
            )
        fallback = getattr(self, "_fallback", None)
        if fallback is not None and settings.llm_fallback_provider_model:
            fb_mode, fb_client, fb_base, fb_key = fallback
            ladder.append((fb_mode, fb_client, fb_base, fb_key,
                            settings.llm_fallback_provider_model))

        started = time.perf_counter()
        last_error: Exception | None = None

        for mode, client, http_base, http_key, candidate in ladder:
            try:
                if mode == "anthropic":
                    text = await self._anthropic_call(
                        client, candidate, system, user, max_tokens, temperature, timeout
                    )
                else:
                    text = await self._openai_compat_call(
                        http_base, http_key, candidate, system, user,
                        max_tokens, temperature, timeout, reasoning_effort,
                    )
                latency = int((time.perf_counter() - started) * 1000)
                if breaker is not None:
                    breaker.record_success()
                return _parse_json(text), latency
            except asyncio.TimeoutError as exc:
                last_error = exc
                log.warning("llm timeout on %s after %.1fs", candidate, timeout)
            except Exception as exc:  # rate limit, 5xx, parse failure
                last_error = exc
                log.warning("llm error on %s: %s", candidate, exc)

        if breaker is not None:
            breaker.record_failure(str(last_error))
        raise LLMUnavailable(str(last_error))

    async def _anthropic_call(
        self, client: Any, model: str, system: str, user: str, max_tokens: int,
        temperature: float, timeout: float,
    ) -> str:
        resp = await asyncio.wait_for(
            client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=[
                    # static prefix stays byte-identical -> cacheable
                    {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                ],
                messages=[{"role": "user", "content": user}],
            ),
            timeout=timeout,
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    async def _openai_compat_call(
        self, http_base: str, http_key: str, model: str, system: str, user: str,
        max_tokens: int, temperature: float, timeout: float,
        reasoning_effort: str | None = None,
    ) -> str:
        # No `response_format` request: not every provider behind this path
        # honours it the same way, and `_parse_json` below already handles
        # both a bare object and one wrapped in a code fence. One tolerant
        # parser is simpler than four provider-specific strictness contracts.
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if reasoning_effort and model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = reasoning_effort
        for attempt in range(len(RATE_LIMIT_BACKOFF) + 1):
            async with httpx.AsyncClient(
                base_url=http_base, timeout=timeout, transport=self._transport
            ) as client:
                resp = await client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {http_key}"},
                    json=payload,
                )

            limited = resp.status_code == 429
            body: dict[str, Any] = {}
            if not limited:
                resp.raise_for_status()
                body = resp.json()
                if "choices" not in body:
                    # A provider error, not a completion. OpenRouter's free tier answers a
                    # rate-limited call this way with HTTP 200; indexing ["choices"] here
                    # crashed with a bare KeyError and lost the verdict with no hint why.
                    error = body.get("error") or {}
                    if isinstance(error, dict):
                        message = str(error.get("message", body))[:200]
                        limited = (error.get("code") in TRANSIENT_CODES
                                   or any(w in message.lower() for w in TRANSIENT_WORDS))
                    else:
                        message = str(error)[:200]
                    if not limited:
                        raise LLMUnavailable(f"provider error: {message}")

            if limited:
                if attempt < len(RATE_LIMIT_BACKOFF):
                    await _sleep(RATE_LIMIT_BACKOFF[attempt])
                    continue
                raise LLMUnavailable(
                    f"rate limited by the provider after {len(RATE_LIMIT_BACKOFF)} retries")

            return body["choices"][0]["message"]["content"]
        raise LLMUnavailable("unreachable")     # the loop always returns or raises


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in response: {text[:200]}")
    # `strict=False`: a smaller/cheaper model reliably produces an otherwise-
    # valid object with a bare newline inside a string value (a bullet list in
    # "concerns", say) instead of the escaped `\n` the spec requires. Rejecting
    # that as unparseable throws away a real, usable answer over one formatting
    # slip json.loads is explicitly built to tolerate.
    return json.loads(text[start : end + 1], strict=False)


#: role -> the Settings field naming that role's provider override. Blank
#: (the field's default) means "use llm_provider" - the plain single-provider
#: behaviour every existing deployment already has.
_ROLE_PROVIDER_FIELD = {
    "analyst": "analyst_llm_provider",
    "chief": "chief_llm_provider",
}

_clients: dict[str, LLMClient] = {}


def get_llm(role: str = "analyst") -> LLMClient:
    """The client for one agent role.

    `role="analyst"` (the 5 fast analysts) and `role="chief"` (Chief, Critic,
    Research - they already share `settings.chief_model`, so they share a
    provider too) resolve independently. Two roles that resolve to the same
    provider share one client, so an unrelated role choice never doubles up
    calls against a single account's rate limit; two roles that resolve to
    different providers really do run against two separate accounts on every
    normal cycle, not just as an error fallback.
    """
    field = _ROLE_PROVIDER_FIELD.get(role)
    provider = (getattr(settings, field, "") if field else "") or settings.llm_provider

    if provider not in _clients:
        _clients[provider] = LLMClient(provider=provider)
    return _clients[provider]


def reset_llm_client() -> None:
    """Test-only: force the next `get_llm()` to re-read `settings`.

    The module-level cache exists so each provider in use shares one client
    per process; without a reset hook, a test that flips a provider setting
    would silently keep talking to whatever provider an earlier test in the
    run happened to construct.
    """
    _clients.clear()

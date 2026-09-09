"""One client, five providers, no network.

`LLMClient` used to hardcode the Anthropic SDK. A Mistral, Groq, Gemini or
OpenRouter key in `.env` did nothing - the config field existed, nothing read
it. That is the exact failure this project's own rule warns about: a key that
silently does nothing is worse than no key.

Anthropic and the four OpenAI-compatible providers now share one interface.
Everything here runs against `httpx.MockTransport` - a real request would test
whether the network is up, not whether the routing and parsing are correct,
and the second is the only thing a provider swap can get wrong.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from alphadesk.agents.base import LLMClient, LLMUnavailable, get_llm, reset_llm_client
from alphadesk.agents.contracts import CircuitBreaker
from alphadesk.config import Settings


def _openai_response(text: str) -> httpx.Response:
    return httpx.Response(
        200, json={"choices": [{"message": {"content": text}}]}
    )


def _transport(handler):
    return httpx.MockTransport(handler)


def _settings(**overrides) -> Settings:
    # `_env_file=None`: these tests assert a specific enabled/disabled outcome
    # from fields they set explicitly. Without this, a real key sitting in this
    # checkout's own `.env` - added for actual use, not for testing - silently
    # changes what every test below measures.
    return Settings(_env_file=None, **overrides)


def _run(coro):
    return asyncio.run(coro)


# ===========================================================================
# provider selection - which mode a client ends up in
# ===========================================================================


def test_anthropic_with_no_key_is_disabled(monkeypatch):
    monkeypatch.setattr("alphadesk.agents.base.settings", _settings(llm_provider="anthropic"))

    assert LLMClient().enabled is False


def test_anthropic_with_a_key_is_enabled(monkeypatch):
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider="anthropic", anthropic_api_key="sk-test"),
    )

    assert LLMClient().enabled is True


@pytest.mark.parametrize(
    "provider,field",
    [("gemini", "gemini_api_key"), ("groq", "groq_api_key"),
     ("mistral", "mistral_api_key"), ("openrouter", "openrouter_api_key")],
)
def test_each_openai_compatible_provider_activates_on_its_own_key(monkeypatch, provider, field):
    """The whole point of this rewrite: these four used to do nothing."""
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider=provider, **{field: "a-real-looking-key"}),
    )

    assert LLMClient().enabled is True


def test_an_unrecognised_provider_is_disabled_even_with_every_key_set(monkeypatch):
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(
            llm_provider="cohere", anthropic_api_key="a", gemini_api_key="g",
            groq_api_key="q", mistral_api_key="m", openrouter_api_key="o",
        ),
    )

    assert LLMClient().enabled is False


def test_a_provider_does_not_read_another_providers_key(monkeypatch):
    """Selecting mistral must not activate on a stray Groq key."""
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider="mistral", groq_api_key="g"),
    )

    assert LLMClient().enabled is False


# ===========================================================================
# cross-provider fallback - the primary hits a rate limit, not a typo
# ===========================================================================


def test_a_rate_limited_primary_falls_through_to_the_fallback_provider(monkeypatch):
    """Mistral's free tier rate-limits; OpenRouter is a different account
    entirely, so it survives that. The whole point of a *provider* fallback
    rather than only a same-provider model fallback."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "mistral" in str(request.url):
            return httpx.Response(429, json={"error": "rate limited"})
        return _openai_response('{"ok": true}')

    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(
            llm_provider="mistral", mistral_api_key="m-key",
            fallback_model="",  # isolate: only the cross-provider tier fires
            llm_fallback_provider="openrouter", openrouter_api_key="or-key",
            llm_fallback_provider_model="mistralai/mistral-large",
        ),
    )
    client = LLMClient(transport=_transport(handler))

    data, _ = _run(
        client.complete_json(system="s", user="u", model="mistral-small-latest", timeout=1.0)
    )

    assert data == {"ok": True}
    assert any("mistral.ai" in c for c in calls)
    assert any("openrouter.ai" in c for c in calls)


def test_no_fallback_provider_configured_means_no_third_tier(monkeypatch):
    """Leaving LLM_FALLBACK_PROVIDER blank (the default) must not invent a
    third attempt out of nowhere."""
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider="mistral", mistral_api_key="m-key", fallback_model=""),
    )
    client = LLMClient(
        transport=_transport(lambda r: httpx.Response(429, json={"error": "limited"}))
    )

    with pytest.raises(LLMUnavailable):
        _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))


def test_fallback_provider_same_as_primary_is_ignored(monkeypatch):
    """Setting LLM_FALLBACK_PROVIDER to the same value as LLM_PROVIDER would
    just retry the identical rate-limited account - not a real fallback."""
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(
            llm_provider="mistral", mistral_api_key="m-key", fallback_model="",
            llm_fallback_provider="mistral", llm_fallback_provider_model="mistral-small-latest",
        ),
    )

    assert LLMClient()._fallback is None


# ===========================================================================
# per-role provider split - analysts and chief can run on different providers
# at the same time, not just as a fallback
# ===========================================================================


def test_a_role_with_no_override_uses_the_default_provider(monkeypatch):
    reset_llm_client()
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider="anthropic", anthropic_api_key="a-key"),
    )

    assert get_llm("analyst")._provider == "anthropic"
    assert get_llm("chief")._provider == "anthropic"


def test_each_role_can_resolve_to_a_different_provider(monkeypatch):
    """The point of this feature: the 5 analysts on one provider, Chief/Critic/
    Research on another, both live on every ordinary cycle."""
    reset_llm_client()
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(
            llm_provider="anthropic", anthropic_api_key="a-key",
            analyst_llm_provider="mistral", mistral_api_key="m-key",
            chief_llm_provider="openrouter", openrouter_api_key="or-key",
        ),
    )

    analyst_client = get_llm("analyst")
    chief_client = get_llm("chief")

    assert analyst_client._provider == "mistral"
    assert chief_client._provider == "openrouter"
    assert analyst_client is not chief_client


def test_two_roles_on_the_same_provider_share_one_client(monkeypatch):
    """Not doubling up calls against one account's rate limit when the split
    is only partial (e.g. only ANALYST_LLM_PROVIDER is set)."""
    reset_llm_client()
    monkeypatch.setattr(
        "alphadesk.agents.base.settings",
        _settings(llm_provider="anthropic", anthropic_api_key="a-key"),
    )

    assert get_llm("analyst") is get_llm("chief")
    reset_llm_client()  # leave a clean cache for tests outside this module


def test_calling_a_disabled_client_raises_rather_than_silently_returning_algo():
    """The caller (`run_analyst`) treats `LLMUnavailable` as the signal to fall
    back to the algorithmic verdict. A client that returned `{}` instead would
    be read as a real, empty answer from the model."""
    client = LLMClient()

    with pytest.raises(LLMUnavailable):
        _run(client.complete_json(system="s", user="u", model="m"))


# ===========================================================================
# the OpenAI-compatible HTTP path - request shape and response parsing
# ===========================================================================


def test_the_request_carries_the_bearer_key_and_both_messages():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = __import__("json").loads(request.content)
        return _openai_response('{"score": 70}')

    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "mist-key-123"
    client._transport = _transport(handler)

    data, latency = _run(
        client.complete_json(system="be terse", user="score this", model="mistral-small-latest")
    )

    assert data == {"score": 70}
    assert latency >= 0
    assert seen["auth"] == "Bearer mist-key-123"
    assert seen["body"]["model"] == "mistral-small-latest"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "score this"},
    ]


def test_a_code_fenced_response_still_parses():
    """Not every model obeys a bare-JSON instruction."""
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.groq.com/openai/v1"
    client._http_key = "k"
    client._transport = _transport(
        lambda r: _openai_response('```json\n{"stance": "bullish"}\n```')
    )

    data, _ = _run(client.complete_json(system="s", user="u", model="m"))

    assert data == {"stance": "bullish"}


def test_a_bare_control_character_inside_a_string_still_parses():
    """Seen for real from ministral-3b-latest: an otherwise-valid object with a
    literal newline inside a string value (a bullet list in "concerns") instead
    of an escaped `\\n`. `json.loads` rejects that by default - `strict=False`
    is the documented way to accept it rather than discarding a usable answer
    over one formatting slip."""
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    raw = '{"concerns": ["line one\nline two"]}'
    client._transport = _transport(lambda r: _openai_response(raw))

    data, _ = _run(client.complete_json(system="s", user="u", model="m"))

    assert data == {"concerns": ["line one\nline two"]}


def test_a_non_json_reply_falls_through_to_the_fallback_model():
    """The ladder: primary fails to parse, the fallback model is tried next -
    exactly the behaviour the Anthropic path already had."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content)
        calls.append(body["model"])
        if body["model"] == "primary-model":
            return _openai_response("not json at all")
        return _openai_response('{"ok": true}')

    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.groq.com/openai/v1"
    client._http_key = "k"
    client._transport = _transport(handler)

    import alphadesk.agents.base as base_module
    original = base_module.settings.fallback_model
    base_module.settings.fallback_model = "fallback-model"
    try:
        data, _ = _run(
            client.complete_json(system="s", user="u", model="primary-model")
        )
    finally:
        base_module.settings.fallback_model = original

    assert data == {"ok": True}
    assert calls == ["primary-model", "fallback-model"]


def test_a_5xx_from_the_provider_is_not_silently_swallowed_as_success():
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    client._transport = _transport(
        lambda r: httpx.Response(500, json={"error": "rate limited"})
    )

    with pytest.raises(LLMUnavailable):
        _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))


# ===========================================================================
# circuit breaker (AG-5)
# ===========================================================================


def test_a_single_failure_does_not_trip_the_circuit():
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    client._breaker = CircuitBreaker(name="test")
    client._transport = _transport(lambda r: httpx.Response(500, json={"error": "down"}))

    with pytest.raises(LLMUnavailable):
        _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))

    assert client._breaker.state.value == "closed"


def test_five_consecutive_failures_open_the_circuit_and_fail_fast():
    """AG-5: without this, a dead provider is retried by every analyst on
    every symbol, every cycle - the deadline is spent entirely on calls that
    were never going to succeed."""
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    client._breaker = CircuitBreaker(name="test", failure_threshold=5)
    client._transport = _transport(lambda r: httpx.Response(500, json={"error": "down"}))

    for _ in range(5):
        with pytest.raises(LLMUnavailable):
            _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))

    assert client._breaker.state.value == "open"

    def _must_not_be_called(request):
        raise AssertionError("circuit was open - the transport must not be hit")

    client._transport = _transport(_must_not_be_called)
    with pytest.raises(LLMUnavailable, match="circuit open"):
        _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))


def test_a_successful_call_keeps_the_circuit_closed_and_resets_failures():
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    client._breaker = CircuitBreaker(name="test")
    client._transport = _transport(lambda r: _openai_response('{"score": 1}'))

    _run(client.complete_json(system="s", user="u", model="m"))

    assert client._breaker.state.value == "closed"
    assert client._breaker.failures == 0


def test_every_candidate_failing_raises_llm_unavailable_not_an_http_error():
    """Callers only ever catch `LLMUnavailable` - a raw `httpx.HTTPStatusError`
    escaping here would not be caught by `run_analyst`'s except clause."""
    client = LLMClient.__new__(LLMClient)
    client._mode = "openai_compat"
    client._http_base = "https://api.mistral.ai/v1"
    client._http_key = "k"
    client._transport = _transport(
        lambda r: httpx.Response(401, json={"error": "bad key"})
    )

    with pytest.raises(LLMUnavailable):
        _run(client.complete_json(system="s", user="u", model="m", timeout=1.0))

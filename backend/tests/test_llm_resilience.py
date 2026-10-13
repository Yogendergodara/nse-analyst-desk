"""The OpenAI-compatible client survives a rate-limited provider (found by the real run).

On the OpenRouter free tier, a rate-limited call answers with an error body that has no `choices`
key. The client indexed `body["choices"]` and died with `KeyError: 'choices'` - eight verdicts lost
in one real run, each reported as "research unavailable" with no hint why - and it never waited and
retried. Hermetic: `httpx.MockTransport`, and the backoff sleep is recorded, not slept.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from alphadesk.agents import base
from alphadesk.agents.base import LLMClient, LLMUnavailable
from alphadesk.config import Settings


def _client(handler, monkeypatch):
    s = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="k",
                 fallback_model="", llm_fallback_provider_model="")
    monkeypatch.setattr(base, "settings", s)
    return LLMClient(transport=httpx.MockTransport(handler), provider="openrouter")


def _ok(text='{"ok": true}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def _call(client):
    return asyncio.run(client.complete_json(system="s", user="u", model="m", max_tokens=50))


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []

    async def record(seconds):
        waited.append(seconds)

    monkeypatch.setattr(base, "_sleep", record)
    monkeypatch.setattr(base, "RATE_LIMIT_BACKOFF", (2.0, 6.0))
    return waited


def test_a_rate_limit_error_body_is_waited_out_and_retried(monkeypatch, sleeps):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(200, json={"error": {"code": 429, "message": "Rate limit exceeded"}})
        return _ok()

    data, _ = _call(_client(handler, monkeypatch))
    assert data == {"ok": True} and len(calls) == 2 and sleeps == [2.0]


def test_an_http_429_is_waited_out_and_retried(monkeypatch, sleeps):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": "slow down"}) if len(calls) == 1 else _ok()

    assert _call(_client(handler, monkeypatch))[0] == {"ok": True} and sleeps == [2.0]


def test_a_persistent_rate_limit_is_a_clear_unavailable_not_a_keyerror(monkeypatch, sleeps):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"error": {"code": 429, "message": "Rate limit exceeded"}})

    with pytest.raises(LLMUnavailable) as caught:
        _call(_client(handler, monkeypatch))
    assert "rate limit" in str(caught.value).lower() and "choices" not in str(caught.value)
    assert len(calls) == 3 and sleeps == [2.0, 6.0], "bounded: 1 try + 2 retries"


def test_a_non_rate_limit_error_body_is_reported_and_not_retried(monkeypatch, sleeps):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"error": {"code": 401, "message": "No auth credentials"}})

    with pytest.raises(LLMUnavailable) as caught:
        _call(_client(handler, monkeypatch))
    assert "No auth credentials" in str(caught.value) and len(calls) == 1 and sleeps == []


def test_a_healthy_provider_pays_no_delay(monkeypatch, sleeps):
    assert _call(_client(lambda r: _ok(), monkeypatch))[0] == {"ok": True} and sleeps == []


def test_the_default_backoff_is_short_and_bounded():
    assert len(base.RATE_LIMIT_BACKOFF) == 2 and sum(base.RATE_LIMIT_BACKOFF) <= 10


def test_an_upstream_overload_is_retried_like_a_rate_limit(monkeypatch, sleeps):
    """OpenRouter relays the model host's own errors in the same body shape."""
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(200, json={"error": {
                "code": 502, "message": "Upstream error from Nvidia: Service temporarily overloaded"}})
        return _ok()

    assert _call(_client(handler, monkeypatch))[0] == {"ok": True} and sleeps == [2.0]


def test_the_research_call_asks_for_a_longer_timeout_than_the_default():
    """A free-tier reasoning model routinely needs more than the analysts' 20-odd seconds."""
    import asyncio as aio

    from alphadesk.agents.research import Document
    from alphadesk.agents.research_verdict import ResearchVerdictAgent
    from alphadesk.config import settings
    from alphadesk.services.filtered_top import Candidate

    seen = {}

    class LLM:
        enabled = True

        async def complete_json(self, **kw):
            seen.update(kw)
            return {"verdict": "approve", "summary": "s"}, 1

    class Provider:
        def fetch(self, symbol, limit=12):
            from datetime import datetime, timezone
            return [Document("d1", "t", "src", "https://x", datetime.now(timezone.utc), "text")]

    agent = ResearchVerdictAgent(Provider(), llm_factory=lambda: LLM())
    candidate = Candidate(symbol="X", name="X Ltd", sector="IT", algo_rank=1, probability=.5, action="WATCH")
    aio.run(agent.judge(candidate, "IT"))
    assert seen["timeout"] == settings.research_llm_timeout_s > 30


def test_reasoning_effort_reaches_only_gpt_oss_models(monkeypatch, sleeps):
    """A provider that does not know the field may reject the whole request, so a model that is not a
    gpt-oss reasoning model must never receive it; the ones that are get it, to stop a tagging call
    spending 2,000 tokens thinking before a 100-token answer."""
    import json

    seen: dict[str, dict] = {}

    def handler(request):
        body = json.loads(request.content)
        seen[body["model"]] = body
        return _ok()

    client = _client(handler, monkeypatch)
    for model in ("openai/gpt-oss-20b", "mistral-large-latest"):
        asyncio.run(client.complete_json(system="s", user="u", model=model, max_tokens=50,
                                         reasoning_effort="low"))
    assert seen["openai/gpt-oss-20b"]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in seen["mistral-large-latest"]

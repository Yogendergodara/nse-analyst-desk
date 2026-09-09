"""`env.sample` is the only documentation anyone reads before adding a key.

A key documented there that `Settings` ignores is a silent no-op: the user
edits `.env`, restarts, and nothing changes. That looks identical to a bad API
key, so it gets debugged against the provider instead of against us.

The reverse drift matters too, though less: a setting nobody documents is one
nobody knows exists.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from alphadesk.config import REPO_ROOT, Settings


def _isolated(**overrides) -> Settings:
    """`Settings(**overrides)`, blind to whatever real `.env` this
    checkout happens to have. Every test below asserts a specific
    enabled/disabled outcome from a field it sets explicitly - without
    this, a real key in the developer's own `.env` (added for actual use,
    not for testing) silently changes what these tests measure.
    """
    return Settings(_env_file=None, **overrides)

SAMPLE = REPO_ROOT / "env.sample"

#: Settings that are deliberately undocumented - internal or derived.
UNDOCUMENTED_OK: set[str] = set()


def _sample_keys() -> list[str]:
    text = SAMPLE.read_text(encoding="utf-8")
    return re.findall(r"^([A-Z][A-Z0-9_]*)=", text, re.M)


def test_the_sample_exists():
    assert SAMPLE.exists(), f"{SAMPLE} is what the setup instructions point at"


@pytest.mark.parametrize("key", _sample_keys())
def test_every_documented_key_is_actually_read(key):
    """The headline failure: someone adds TAVILY_API_KEY to `.env`, restarts,
    and search stays off because no field ever reads it."""
    assert hasattr(Settings(), key.lower()), (
        f"{key} is documented in env.sample but no Settings field reads it"
    )


def test_no_setting_is_left_undocumented():
    documented = {k.lower() for k in _sample_keys()}
    fields = set(Settings.model_fields) - UNDOCUMENTED_OK

    missing = sorted(fields - documented)

    assert not missing, f"settings with no entry in env.sample: {missing}"


def test_the_sample_ships_no_actual_secrets():
    """It is committed. A real key in it is published the moment it is pushed."""
    text = SAMPLE.read_text(encoding="utf-8")

    for line in text.splitlines():
        if not re.match(r"^[A-Z][A-Z0-9_]*=", line):
            continue
        name, _, value = line.partition("=")
        if any(w in name for w in ("KEY", "SECRET", "PASSWORD", "TOKEN")):
            assert not value.strip(), f"{name} has a value in a committed file"


# ===========================================================================
# the properties that decide whether a provider is live
# ===========================================================================


def test_an_unrecognised_provider_does_not_report_itself_as_enabled():
    """`agents/base.py` only wires the five providers in `_PROVIDER_KEYS`. A
    typo'd or unsupported provider name must not read as enabled just because
    some key happens to be set."""
    settings = _isolated(llm_provider="cohere", anthropic_api_key="sk-test")

    assert settings.llm_enabled is False


@pytest.mark.parametrize(
    "provider,field", [
        ("anthropic", "anthropic_api_key"),
        ("gemini", "gemini_api_key"),
        ("groq", "groq_api_key"),
        ("mistral", "mistral_api_key"),
        ("openrouter", "openrouter_api_key"),
    ],
)
def test_every_wired_provider_is_enabled_once_keyed(provider, field):
    """All five are genuinely wired in `agents/base.py`: Anthropic natively,
    the rest through a shared OpenAI-compatible HTTP path."""
    settings = _isolated(llm_provider=provider, **{field: "a-key"})

    assert settings.llm_enabled is True


def test_a_selected_provider_with_no_key_is_not_enabled():
    settings = _isolated(llm_provider="anthropic", anthropic_api_key="   ")

    assert settings.llm_enabled is False


def test_a_provider_does_not_borrow_another_providers_key():
    """Setting GROQ_API_KEY must not light up Anthropic - each field is read
    only when its own provider is selected."""
    settings = _isolated(llm_provider="anthropic", groq_api_key="g")

    assert settings.llm_enabled is False


def test_keys_present_is_reported_separately_from_enabled():
    """Two different questions: what is configured, and what can be used."""
    settings = _isolated(
        llm_provider="cohere", groq_api_key="g", mistral_api_key="m"
    )

    assert set(settings.llm_keys_present) == {"groq", "mistral"}
    assert settings.llm_enabled is False


def test_search_needs_both_a_provider_and_its_own_key():
    """A Brave key with tavily selected must not read as configured search."""
    assert _isolated(search_provider="tavily", brave_api_key="b").search_enabled is False
    assert _isolated(search_provider="tavily", tavily_api_key="t").search_enabled is True
    assert _isolated(search_provider="", tavily_api_key="t").search_enabled is False


def test_rss_feeds_parse_into_a_list():
    settings = _isolated(news_rss_feeds="https://a/feed, https://b/feed ,")

    assert settings.rss_feeds == ["https://a/feed", "https://b/feed"]


# ===========================================================================
# env.sample must never be read as a live config source
# ===========================================================================
#
# It was, for a while. `env_file=(".env", "env.sample")` loads later files
# with higher precedence, so `env.sample` - every field blank by design -
# silently overwrote whatever a real `.env` set, the moment both existed on
# the same filesystem. A key a user pastes into `.env` would vanish back to
# blank on the very next `Settings()` call. Docker never showed it only
# because `env.sample` is dockerignored inside the image.


def test_a_real_env_file_is_not_overwritten_by_the_sample(tmp_path):
    """The regression this file exists to prevent. Simulates exactly the
    layout a real checkout has: both files present, `.env` holding a real
    value for a key `env.sample` documents blank.

    `env.sample` sits right next to the `.env` this test points at - if
    `Settings` ever again reads both, the sample's blank silently wins, same as
    it did in production for every user-set key until this was found.
    """
    (tmp_path / ".env").write_text("MISTRAL_API_KEY=a-real-key\n", encoding="utf-8")
    (tmp_path / "env.sample").write_text("MISTRAL_API_KEY=\n", encoding="utf-8")

    settings = Settings(_env_file=tmp_path / ".env")

    assert settings.mistral_api_key == "a-real-key"


def test_settings_reads_only_the_dot_env_file():
    """However this is wired, it must be a single file. A tuple with
    `env.sample` in it reintroduces the exact bug above the moment the sample
    doesn't stay in perfect lockstep with the class defaults."""
    env_file = Settings.model_config["env_file"]

    assert env_file == REPO_ROOT / ".env"


def test_the_default_run_needs_no_credentials_at_all():
    """The mock path must stay reachable with an empty environment - it is what
    every test and every first run depends on."""
    settings = _isolated()

    assert settings.market_adapter == "mock"
    assert settings.llm_enabled is False
    assert settings.search_enabled is False


# ===========================================================================
# the container has to see the file too
# ===========================================================================


def test_compose_passes_the_env_file_to_the_backend():
    """`.env` is gitignored and dockerignored, so the container cannot read it
    from disk - `REPO_ROOT` resolves to `/` in the image and nothing is there.
    Without an `env_file` entry, every key added to `.env` silently does
    nothing in Docker, which is indistinguishable from a bad key.
    """
    compose = pathlib.Path(REPO_ROOT / "docker-compose.yml")
    if not compose.exists():
        pytest.skip("no compose file in this checkout")

    text = compose.read_text(encoding="utf-8")
    backend = text.split("  backend:", 1)[-1].split("\n  frontend:", 1)[0]

    assert "env_file" in backend, "backend service never receives .env"
    assert ".env" in backend

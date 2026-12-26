"""Runtime configuration. Everything tunable lives here, nothing is hard-coded downstream."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # `.env` only. `env.sample` is a template meant to be copied to `.env`, not
    # a second config source - and pydantic-settings loads a tuple of files in
    # order with the LAST one winning per key. With env.sample listed second,
    # it does not "fill gaps": it overwrites every key `.env` sets, back to
    # blank, because every field in it is blank by design. A real key someone
    # pastes into `.env` was silently discarded the moment both files existed
    # on the same filesystem - exactly true for local runs (Docker is
    # unaffected only because `env.sample` is dockerignored inside the image).
    # The class field defaults already carry the "blank = off" behaviour
    # env.sample's blanks were duplicating, so there is nothing to gain by
    # reading it here at all.
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # infrastructure
    database_url: str = "postgresql://alphadesk:alphadesk@localhost:5433/alphadesk"
    redis_url: str = "redis://localhost:6380/0"

    # llm — blank key means algo-only mode, which is a fully supported way to run
    #
    # `anthropic` uses its native SDK (the only one of these with prompt-cache
    # support). `gemini`, `groq`, `mistral` and `openrouter` all speak the same
    # OpenAI-compatible /chat/completions shape and share one HTTP path
    # (agents/base.py::_OPENAI_COMPATIBLE) — all five are real, working
    # providers, not placeholders. Whichever is set, ANALYST_MODEL/CHIEF_MODEL/
    # FALLBACK_MODEL must all name models from *that same* provider — the
    # client has no way to tell a misspelled model id from a wrong-provider one.
    llm_provider: str = "anthropic"
    # Per-role override. Blank means "use llm_provider" - the previous,
    # single-provider behaviour. Set one or both to run different agent roles
    # on different providers at the same time (e.g. the 5 fast analysts on
    # Mistral, Chief/Critic/Research on OpenRouter) - a genuine split of work,
    # not a fallback: both accounts are hit on every normal cycle.
    analyst_llm_provider: str = ""
    chief_llm_provider: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""
    mistral_api_key: str = ""
    openrouter_api_key: str = ""
    analyst_model: str = "claude-sonnet-5"
    chief_model: str = "claude-opus-5"
    fallback_model: str = "claude-haiku-4-5-20251001"

    # A second provider, tried only after the primary provider AND its own
    # same-provider fallback_model both fail - the case this exists for is a
    # rate limit on the primary (e.g. Mistral's free tier), not a config
    # mistake. Blank means no cross-provider fallback, which is the default.
    llm_fallback_provider: str = ""
    llm_fallback_provider_model: str = ""

    # market data — free options only. Kite (paid, ~Rs 2,000/mo, daily-expiring
    # tokens) was cut: this project runs on free resources, and the day that
    # changes is the day to add a paid adapter deliberately, not carry one
    # unused in the meantime.
    #   mock      synthetic, no credentials, the default
    #   yfinance  free, no key, unofficial — Yahoo ToS is personal use only
    #   angelone  free official NSE feed, needs a (free) demat account — real
    #             ticks, for later; not needed to run on real prices today
    market_adapter: str = "mock"
    angelone_api_key: str = ""
    angelone_client_id: str = ""
    angelone_password: str = ""
    angelone_totp_secret: str = ""

    # fundamentals — PE, debt/equity, ROCE, market cap
    #   none      the screener and themed queries fall back to what the price
    #             feed carries, and anything missing stays None
    #   yfinance  free, patchy for Indian names, personal use only
    fundamentals_provider: str = "none"

    # news — NewsAPI was cut: its free tier is 24h-delayed and non-commercial
    # only, strictly worse than RSS, which needs no key at all.
    #   rss        free, no key, no limit
    #   marketaux  free tier, 100/day, carries entity sentiment
    news_provider: str = "rss"
    marketaux_api_key: str = ""
    news_rss_feeds: str = (
        "https://www.moneycontrol.com/rss/business.xml,"
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms,"
        "https://www.livemint.com/rss/markets"
    )

    # web search — one provider, not several
    #   tavily  free tier 1,000 queries/month, built for agent use
    #   brave   free tier 2,000 queries/month, 1 query/second
    search_provider: str = ""
    tavily_api_key: str = ""
    brave_api_key: str = ""

    # funnel (§2.2 of the spec: 500 -> 50 -> 15 -> 10)
    universe_size: int = 500
    screen_output: int = 50
    # Filtered Top 10 (NEXT_FIXES P-9). Bounds on the research stage, not fitted numbers.
    research_batch_spare: int = 2          # research slots-left + this many at once
    research_max_candidates: int = 30      # never research more names than this
    research_time_budget_s: float = 90.0   # after this, answer partially and finish behind it
    research_cache_ttl_h: float = 24.0     # a verdict is reused for the same question this long
    research_concurrency: int = 6          # parallel research calls (mind free-tier rate limits)
    research_max_tool_calls: int = 6       # per company: one web search plus this minus one fetches
    # A research verdict reads several documents and a reasoning model can take a while; the
    # analysts' agent_timeout_seconds (8 s) is far too short for it on a free tier.
    research_llm_timeout_s: float = 60.0
    # Below this share of the universe with usable history the cycle refuses to
    # classify a regime or rank anything (GAPS R-5). A policy bound, not fitted.
    min_data_coverage: float = 0.5
    rank_output: int = 15
    final_picks: int = 10

    # orchestration budget (ORCH-1, ORCH-5)
    #
    # The spec's own target (NFR-105) is a 5s cycle - tuned for Anthropic's
    # typically-fast responses on a small workload. These defaults keep that
    # number honest for the documented case; a real, free-tier LLM provider
    # under a real network, answering several candidates in sequential
    # batches, routinely needs more than 5s total and more than 3s per call.
    # Set these back down once running on infrastructure that actually meets
    # the original target - loosening them here is a disclosed trade for
    # getting real answers, not a new default the spec's NFR-105 was reset to.
    cycle_deadline_seconds: float = 25.0
    agent_timeout_seconds: float = 8.0
    agent_batch_size: int = 5
    analyst_quorum: int = 4

    # AG-4: a per-tool-call deadline on the MCP surface, distinct from the
    # per-LLM-call `agent_timeout_seconds` above. Comfortably above
    # `research.fetch_document`'s own worst case (10s HTTP fetch + up to 20s
    # sandboxed PDF parse) so a legitimately slow-but-succeeding call is never
    # the one this clips.
    mcp_tool_timeout_seconds: float = 45.0

    # risk defaults
    default_capital: float = 1_000_000.0
    risk_pct_per_trade: float = 0.01
    min_risk_reward: float = 1.8
    max_per_sector: int = 3

    # §9.4: surfaced as a warning, not an automatic halt - the manual kill
    # switch (api/app.py::engage_kill_switch) is deliberately not automatic,
    # because a metric ticking back over the line proves nothing on its own.
    # This gives a human the number to act on, not a trigger that acts for them.
    max_drawdown_warning_pct: float = 15.0

    # auth
    jwt_secret: str = ""
    seed_admin_email: str = ""
    seed_admin_password: str = ""

    # notification channels (each registers only when configured)
    vapid_public_key: str = ""
    vapid_private_key: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    notify_email_to: str = ""
    telegram_webhook_url: str = ""

    # portfolio
    target_volatility: float = 0.15
    # Health/verdict recompute cadence for the background loop (FR-503/FR-504,
    # NFR-108). Without this loop, a stop-loss breach only fires when the
    # affected user happens to have the Portfolio page open polling the REST
    # endpoint - closed tab, no alert.
    position_health_poll_seconds: int = 30

    # ml
    model_dir: str = "models"

    # observability
    otlp_endpoint: str = ""
    trace_sample_rate: float = 0.1

    # api
    # Container default; set API_HOST=127.0.0.1 to bind to localhost only.
    api_host: str = "0.0.0.0"  # nosec B104
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173"
    log_level: str = "INFO"

    #: Keys present, whatever is wired. Useful for a status page; not a
    #: statement that any of them can be used yet.
    _PROVIDER_KEYS = {
        "anthropic": "anthropic_api_key",
        "gemini": "gemini_api_key",
        "groq": "groq_api_key",
        "mistral": "mistral_api_key",
        "openrouter": "openrouter_api_key",
    }

    @property
    def llm_enabled(self) -> bool:
        """True only when the selected provider actually has a client behind it.

        `agents/base.py` wires Anthropic (native SDK, prompt caching) and
        Gemini/Groq/Mistral/OpenRouter (a shared OpenAI-compatible HTTP path).
        A provider outside that set — or one inside it with no key — must not
        report itself enabled: that would turn a missing integration into a
        silent algo-only run that claims otherwise.
        """
        field = self._PROVIDER_KEYS.get(self.llm_provider)
        if field is None:
            return False
        return bool(getattr(self, field, "").strip())

    @property
    def llm_keys_present(self) -> list[str]:
        return [
            name
            for name, field in self._PROVIDER_KEYS.items()
            if getattr(self, field, "").strip()
        ]

    @property
    def search_enabled(self) -> bool:
        key = {"tavily": self.tavily_api_key, "brave": self.brave_api_key}.get(
            self.search_provider, ""
        )
        return bool(key.strip())

    @property
    def rss_feeds(self) -> list[str]:
        return [f.strip() for f in self.news_rss_feeds.split(",") if f.strip()]

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

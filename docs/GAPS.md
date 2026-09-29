# AlphaDesk — Gap Register

| | |
|---|---|
| **Date** | 2026-09-02 |
| **Codebase** | ~1,100 tests passing, 15 skipped (Postgres/Redis unreachable on the build machine) |
| **Purpose** | Every known gap, honestly classified, with a fix order |
| **Companion** | [`PROJECT_SPEC.md`](PROJECT_SPEC.md) — what we said we'd build |

---

## 0. The one that matters

> **Nothing in this system has touched real market data.**

Every accuracy number, learned weight, calibration curve and memory in this repo was produced by a synthetic feed. The mock adapter is internally consistent — real betas, correlations, volatility clustering, event gaps — but it is noise with realistic statistics, not the NSE.

That single fact outranks all 60 gaps below. A perfectly engineered measurement instrument that has never measured anything real is still unvalidated. **Honest production readiness: ~3/10**, and no amount of Kubernetes, DR runbooks or cost modelling moves that number. Only real data does.

Everything in this register should be read against that backdrop: the ordering below is *"what unblocks real validation soonest"*, not *"what looks most like a production checklist"*.

---

## 0a. The second one that matters — **CLOSED 2026-09-02**

> **Eleven modules were written, unit tested, reported as "implemented" — and imported by nothing.**

They were correct code that never ran. Unit tests could not catch it: a unit test imports the module itself, so it passes whether or not the product uses it. Three of the eleven had been reported to the user as *closed gaps*:

| Module | What was actually happening |
|---|---|
| `api/ws_protocol.py` | `/ws/stream` served an in-file hub that **accepted anonymous connections** and streamed the same portfolio data the REST API guards behind a bearer token |
| `data/ingest_quality.py` | Live ticks reached the indicator engine **unvalidated** — a zero price during a vendor outage flowed straight through to a recommendation |
| `data/corporate_actions.py` | Price series were **never adjusted**. Measured on the mock's raw tape, a 5:1 split left the 200-day average at ₹12,947 against a ₹3,122 close with RSI 23.5 — an ordinary stock rendered as a collapse |
| `algo/publication.py` | No gate, no kill switch. Conviction went straight to the UI |
| `algo/forensics.py` | Zero tests, zero callers |
| `algo/gbdt.py` | Ranking was logistic-only |
| `api/contracts.py` | Rate limits and idempotency **defined and never installed** — a control that reads as present in review and does nothing in production |
| `tracing.py`, `data/lifecycle.py`, `data/retention.py` | No caller |

**All eleven are now wired**, each with integration tests that exercise the path through the running system rather than the module in isolation. `tests/test_no_dead_modules.py` walks the import graph and fails if any of them loses its caller again.

**The lesson, recorded because it will recur:** "implemented and tested" is not the same claim as "runs". Only the second one is worth anything, and only an integration test can make it.


---

## 0b. Data isolation — **FIXED 2026-09-02**

Found while auditing the middleware wiring, by writing a test that created a
position as one user and read it back as another.

> **Every user shared one portfolio, and one notification feed.**

`positions.user_id` and `notifications.user_id` have been in the schema since
migration 001, with foreign keys added in 002. The application layer never used
either. Any authenticated user could read, and delete, any other user's
holdings. The portfolio route carried the docstring *"A-3: a user sees only
their own book"* the entire time — a comment asserting a guarantee the code did
not provide, which is worse than no comment.

Permission tests did not catch it. They check *whether* a caller may write to a
portfolio, never *whose* portfolio they get back.

| Fixed | Detail |
|---|---|
| Portfolio reads and writes | Scoped to `user.id` through service and both store backends |
| Position deletion | Someone else's id returns **404, not 403** — a 403 confirms the position exists and lets a caller enumerate holdings |
| Corporate actions | Filing a split no longer rewrites every other user's quantity in that symbol |
| Notification feed | Personal alerts scoped; desk-wide notices (regime change) still reach everyone |
| Mark-as-read | One user can no longer silently suppress another's stop-loss alert |
| Alert dedup | Was keyed on symbol alone, so the first user to breach a stop in RELIANCE **suppressed that alert for everyone else holding it** |
| WebSocket alerts | Addressed to one recipient, and kept out of the shared replay buffer |
| `/api/notifications/{id}/deliveries` | Had **no authentication at all** — delivery records name the channel and address |
| Rate limits | `request.state.user_id` was never set, so every "per user" quota was silently per-IP: one person in a shared office exhausted everyone's analysis budget |
| `/api/system/metrics`, `/api/backtest` | Were public. The second replays 150 sessions of the funnel for one unauthenticated request |

`tests/test_no_dead_modules.py` now holds an explicit allowlist of public
routes, so a new endpoint cannot become world-readable by someone forgetting a
parameter.

---

## 0c. Notification state persistence — **FIXED 2026-09-02**

Preferences, channel verification, custom alert rules and digest slots were all
implemented, all wired to working API routes, and all held **in process
memory**. A restart reverted every user's configuration silently, and in the
dangerous direction: a trigger someone turned off comes back on, quiet hours
stop applying at 3am, a deleted alert starts firing again, and a revoked email
address becomes deliverable.

Migration `003_notification_state.sql` adds a per-user preferences table and an
`alert_rules` table; both store backends implement it; the stores write through
on every mutation and rehydrate at startup. A failed write is logged and the
request still succeeds on the in-memory copy — an unreachable database degrades
rather than 500s.


---

## 1. How this register is scored

| Severity | Meaning |
|---|---|
| **BLOCKER** | Prevents real-world validation, or is a live security hole |
| **HIGH** | Wrong or unsafe behaviour once real users/data exist |
| **MEDIUM** | Real gap, degrades quality, not dangerous |
| **LOW** | Polish, or matters only at scale |
| **DEFER** | Correctly out of scope *for this project's current stage* — see §9 |

| Status | Meaning |
|---|---|
| **OPEN** | Not started |
| **PARTIAL** | Works in one path, missing in another |
| **DONE** | Implemented and covered by a test |
| **WRONG** | Shipped, but incorrect — must be corrected, not just extended |

---

## 2. Fix order (the actual plan)

### Tier 0 — before anything else (1–2 weeks)

| # | Item | Why first |
|---|---|---|
| 1 | ~~**SSRF + prompt-injection guards** on the research agent (§4.1)~~ | **CLOSED 2026-09-08** — was guard logic with no real network call behind it; now a real streamed fetch with per-hop redirect re-validation, sandboxed PDF parsing, and a wired search provider |
| 2 | ~~**Correct the four documentation errors** (§3)~~ | **CLOSED** — all six corrections applied in `PROJECT_SPEC.md` |
| 3 | ~~**Real NSE data adapter** (§5.1)~~ | **CLOSED** — `adapters/yfinance_nse.py`, schema-conformant with `mock_nse`, selectable via `MARKET_ADAPTER=yfinance`. Not yet the default (§5.1 below) |

### Tier 1 — makes it a real system (3–5 weeks)

| # | Item | Status |
|---|---|---|
| 4 | ~~Auth, JWT, RBAC, per-user data isolation (§6)~~ | **CLOSED**, see §0b |
| 5 | ~~MCP handlers for the 10 declared-but-unimplemented servers~~ | **CLOSED**, see §10 AG-1 |
| 6 | ~~Redis: cache, pub/sub, distributed rate limiting (§5.5)~~ | **CLOSED 2026-09-08** |
| 7 | ~~Notification channels actually registered + prefs persisted + digests (§7)~~ | **CLOSED**, see §0c |
| 8 | Data integrity: candle CA adjustment, index membership, ISIN, delisting (§5.2–5.4) | Partial — see §5.2–5.4 |
| 9 | Automated MLOps loop: drift detection → retrain trigger (§8.3) | Open |
| 10 | Frontend: compile it, Risk Center, prefs UI, service worker (§10) | Open |

### Tier 2 — hardening once it's used (4–6 weeks)

API contracts, WebSocket protocol, DB constraints/indexes/retention jobs, OTel tracing, CI, load test, execution-simulation depth, compliance/licensing review.

### Tier 3 — deferred until there are users

K8s topology, DR/RPO/RTO, cost-per-user modelling, personas, A/B framework, on-call. See §9 for why.

---

## 3. Corrections — things the spec gets wrong

These are not missing features. They are **claims already made that the code does not support**. Highest priority to fix because they mislead.

| ID | Claim in the spec | Reality | Fix |
|---|---|---|---|
| **C-1** | §6.4: *"Numbers can be wrong — impossible"* | **Overclaim.** The validator prevents *invented* numbers. It does nothing about misread facts, wrong causal reasoning, misleading synthesis, stale facts, or prompt injection | Reword: *"numeric hallucination structurally prevented; qualitative hallucination remains possible and is not fully mitigated"* |
| **C-2** | §5.1 says the fast lane is plain asyncio; §5.10 repo layout still says `orchestrator/ LangGraph graph` | **Internal contradiction** introduced when the decision changed | Make the layout and HLD diagram consistent with asyncio; LangGraph only in `research/` |
| **C-3** | §8.2 FR-805a: *"a new outcome contradicting an existing memory supersedes it"* | **Too aggressive.** One contradicting observation should not overturn a belief built from many. Current code supersedes on a single write | Require accumulated counter-evidence (≥ MIN_EVIDENCE contradicting) and a confidence test before supersession |
| **C-4** | §2.3 FR-307: Chief *"does not call data tools directly"* — but §5.3.1 grants it `algo`, `memory`, `notify` (write) | **Contradiction.** Also, the Chief should not have notify **write** access at all: alerts are owned by the deterministic engine | Reduce Chief to `risk` + `portfolio` (constraint checks) + `research` (dossier read). Remove notify write entirely |
| **C-5** | Spec calls the feedback loop *learning*; a reviewer read it as reinforcement learning | It is **supervised learning + outcome monitoring**. No policy, no reward, no sequential decision | State explicitly that RL is *not* used and why supervised is the correct choice here |
| **C-6** | §2.3 header says *"7 agents"* | There are **8 logical roles**: 5 analysts + Research + Chief + Critic | Correct the count |

---

## 4. Security

### 4.1 Research agent — **CLOSED 2026-09-08**

The chain `web_search(query)` → `fetch_document(url)` → LLM synthesis previously had the guard *logic* written (`security/fetch.py`) but not wired to a real network call — `fetch_document` validated the URL, then fetched an empty string; `web_search` always returned `results: []`. Correct-looking code with no caller is the exact failure this repo has been burned by before (§0a).

| ID | Gap | Status |
|---|---|---|
| S-1 | No SSRF protection on `fetch_document(url)` | **DONE** — `validate_url()` runs before any socket opens |
| S-2 | No private/loopback/link-local IP blocking | **DONE** — `resolve_and_check()` requires every resolved address to be public (DNS-rebinding safe) |
| S-3 | No redirect chain validation | **DONE** — `fetch_document` now follows redirects manually (`follow_redirects=False`) and calls `validate_redirect()` on every hop before following it |
| S-4 | No URL allow/deny list | **DONE** — `DEFAULT_ALLOWED_HOSTS` |
| S-5 | No prompt-injection detection on fetched content | **DONE** — `scan_for_injection()`, heuristic, documented as non-exhaustive |
| S-6 | No content isolation | **DONE** — `wrap_untrusted()` envelope |
| S-7 | No maximum document size / PDF page cap | **DONE** — body is streamed under `MAX_DOCUMENT_BYTES`, aborted mid-download rather than after; PDF pages capped at `MAX_PDF_PAGES` |
| S-8 | No malicious-document sandboxing | **DONE** — PDF parsing runs in a `ProcessPoolExecutor` worker with a 20s timeout and (on POSIX) an `RLIMIT_AS` memory cap; a hostile PDF can only take down the throwaway worker |
| S-9 | No executable/attachment rejection | **DONE** — `BLOCKED_EXTENSIONS` |

`web_search` now calls the configured provider (Tavily or Brave — `search_provider` in config, already scaffolded but never used) and re-runs every result URL through `validate_url()` before returning it, so a provider result off the allow-list is dropped at the source rather than trusted downstream. With no provider key configured it still returns an honest empty list, not a fabricated one.

Tests added in `tests/test_mcp_handlers.py` are hermetic (`httpx.MockTransport`, no real network): a 200 from an allowed host returns wrapped text; injected instructions are flagged and redacted; a redirect to `169.254.169.254` is refused at the hop; an oversized body is refused mid-stream; a PDF is parsed out-of-process; a search result off the allow-list is filtered out.

**Not done:** the injection heuristic is still pattern-based, not eliminated — stated as a limit, not a gap, in `security/fetch.py`'s own docstring. No search provider API key is configured in this environment, so `web_search` is wired but dormant until one is (`SEARCH_PROVIDER=tavily|brave` + the matching key).

**A material scope correction, found while investigating AG-4 (below).** Traced who actually calls `fetch_document`/`web_search` in the running application, not just where they're declared: **nobody, currently.** `agents/research.py::ResearchAgent` takes a `DocumentProvider` injected at its call site, and the one that's actually wired (`api/app.py::research_symbol`'s inline `_Provider`) only calls `adapter.news(symbol)` — the yfinance/mock news feed. It never calls `web_search` or `fetch_document`. Those two are exposed solely through the MCP server surface (`mcp_servers/handlers.py`, `mcp_servers/runner.py`), which `runner.py`'s own docstring says is for *"an MCP client (Claude Desktop, Claude Code)"* — an external tool connecting to this server, not AlphaDesk's own internal research pipeline. This doesn't undo the SSRF fix — the guard is real and still closes a genuine hole in the MCP surface, which is reachable by anyone who can connect an MCP client to it — but it does mean **the internal research agent's actual source diversity today is limited to whatever the news adapter returns**, not the broader tiered web research (`SourceTier.FILING/MEDIA/OTHER`, `DEFAULT_ALLOWED_HOSTS` naming nseindia.com/moneycontrol.com/screener.in/etc.) the architecture is designed for. Wiring `web_search`/`fetch_document` into `_Provider` is a real, separate piece of future work, not done here.

**A second, unrelated bug found in the same `_Provider`, fixed 2026-09-08:** it discarded the real article URL `adapter.news()` already returns and fabricated `https://nseindia.com/{symbol}/{i}` instead — a page that does not exist. Every citation in every research dossier pointed nowhere real; nothing caught it because the endpoint appeared only in rate-limit/timeout contract tests, never invoked end-to-end with an assertion on its output. Fixed: `_Provider.fetch()` now uses the real `item["url"]` and drops items that don't have one (a citation with no verifiable source is worse than no citation), and honours its own `limit` parameter, which it previously ignored entirely. `adapters/mock_nse.py::news()` gained a synthetic-but-real `url` field to match (it had none), since without it the fix would have made every dossier on mock data empty. New test: `tests/test_research_citations.py`.

### 4.2 Platform security

**Severity: HIGH · Status: OPEN** — every item below is absent.

Access-token lifetime · refresh rotation/revocation · password policy · account recovery · MFA · session/device management · JWT key rotation · CSRF · CSP and security headers · secret rotation · KMS key rotation · internal service TLS · DB credential management · Redis auth · MCP server authn/authz · MCP process isolation · dependency scanning · image scanning · SAST/DAST · audit-log immutability and retention · admin privilege-escalation protection.

---

## 5. Data layer

### 5.1 Real market data — **PARTIAL, most of it now real** (was BLOCKER · OPEN)

`adapters/yfinance_nse.py` implements the same `MarketDataAdapter` protocol as
`mock_nse` — `history`, `financials`, `earnings`, `corporate_actions`,
`scrip_status`, `news` — selected with `MARKET_ADAPTER=yfinance`. Verified live
in this session (not just read): `history('RELIANCE', 10)` returned real
OHLCV through today's date (2026-09-08), `financials('RELIANCE')` returned a
populated statement dict, `news('RELIANCE')` returned 4 real headlines. This is
the single biggest gap in the whole register (§0) moving from theoretical to
partially real.

| ID | Gap | Status |
|---|---|---|
| D-1 | No broker/execution adapter (Kite/Upstox/Dhan) | **Still open, but likely out of scope** — this product has no order-placement path (§0, "Advisory only") and never will; a broker adapter would only matter for real portfolio-holdings sync, which is a different feature, not a data-quality gap |
| D-2 | No real fundamentals feed | **DONE** — `financials()`/`earnings()` hit Yahoo, return `{}` (not zeros) when a statement is missing, verified live above |
| D-3 | No real news/filings feed | **DONE** — `news()` hits Yahoo, with an explicit ticker-relevance check because Yahoo's NSE news attribution is unreliable (documented in the adapter itself) |
| D-4 | No vendor schema normalisation contract | **DONE** — enforced structurally: both adapters implement the same protocol, so `services/cycle.py` and everything downstream is adapter-agnostic by construction |
| D-5 | No vendor failover priority or reconciliation rules | **Still open** — only one real vendor is wired, so there is nothing to fail over *between* yet; matters again the day a second real feed is added |
| D-26 | `market_adapter` still defaults to `"mock"` in `config.py`; yfinance is opt-in via env var, not the default | **OPEN** — a deliberate switch, not an oversight, but worth a decision: flip the default now that it's verified working, or keep mock as the safe default until broader validation |

### 5.2 Corporate actions — **CLOSED 2026-09-08** (was HIGH · PARTIAL)

| ID | Gap | Status |
|---|---|---|
| D-6 | Position adjustment on bonus/split | **DONE** — `test_portfolio.py`, idempotent |
| D-7 | **Candle series adjustment** | **DONE.** Applied in the cycle before indicators. Measured: on an unadjusted 5:1 split the 200-day average sat at ₹12,947 against a ₹3,122 close with RSI 23.5 — an ordinary stock rendered as a collapse |
| D-8 | CA source priority when vendors disagree | **Already DONE, mis-tracked as OPEN** — `SOURCE_PRIORITY` (exchange filing > registrar > vendor > manual) is used by `dedupe_actions()` |
| D-9 | CA effective-timestamp semantics (ex-date vs record date) | **Already DONE, mis-tracked as OPEN** — `adjust_series()` applies strictly before the ex-date (`out.index < ex`), with an explicit `# D-9` comment at the point of enforcement |
| B-6 | **CA adjustment during backtest replay — CLOSED 2026-09-08.** `services/cycle.py` always adjusted; `services/backtest.py` read `adapter.history()` directly at both call sites (pick generation and forward-window evaluation) and never adjusted at all. A strategy could be validated in a live cycle against a correct series and backtested against a distorted one, with nothing catching the mismatch because each path used its own separately-mocked adapter in tests. New shared helper `corporate_actions.adjusted_history(adapter, symbol, bars, as_of=None)` is now the one path to OHLCV in both `cycle.py` and `backtest.py`. Caught for real: `tests/test_backtest.py::test_entry_price_equals_the_close_available_at_decision_time` started failing the moment the fix was applied to `backtest.py` alone (`4511.27` vs `9022.53` — exactly a 2x split factor) because the test's own independent check still read unadjusted history; fixing the test to adjust too is what makes this a genuine regression guard rather than a coincidence. | **DONE** |

### 5.3 Symbol lifecycle — **OVERCLAIMED, corrected 2026-09-08 — the header was wrong, not the code**

`data/lifecycle.py` is a complete, well-tested implementation of D-10 through D-15 (`TradabilityService`, `SymbolResolver`, `IndexMembership`, merger/session handling), and it does have a live caller: `services/cycle.py` checks `TRADABILITY.check(symbol, started)` before screening each symbol, guarded by `if TRADABILITY is not None`. That guard is the whole story — **`set_tradability()` is never called anywhere in the codebase**, including app startup, so `TRADABILITY` is `None` in every real run today and every one of D-10 through D-15's protections is currently inert. The module's own comment gives away the intent: *"Populated from the venue master at startup"* — nothing does.

**Traced why this isn't a quick wire-in like §5.5/§5.2 were, and deliberately not forced:** `TradabilityService.check()` treats a symbol absent from its `SymbolResolver` as `"unknown symbol"` — i.e. **untradeable, excluded**. No adapter in this codebase (`mock_nse` or `yfinance_nse`) provides real ISIN-continuity, listing-status, or index-constituent-history data to populate that resolver — `universe()` on both returns only `symbol`/`name`/`sector`/`isin`, nothing about delisting, series, or membership spans. Calling `set_tradability()` with a resolver built from what's actually available would leave most or all of the real universe as `"unknown symbol"` on day one — silently refusing the whole screen, which is a worse failure than the current inert-but-honest state, and exactly the outcome the module's own permissive-when-`None` design was built to avoid. This needs a real scrip-master/venue-master feed (bhavcopy or equivalent) before it can be wired safely, not a code change.

| ID | Gap | Status |
|---|---|---|
| D-10 | Point-in-time index membership never populated or queried → backtests carry survivorship bias despite the table existing | Code complete (`IndexMembership`, `survivorship_delta`), **zero callers**, blocked on a real index-constituent-history feed |
| D-11 | ISIN continuity unused → a renamed ticker silently splits its history in two | Code complete (`SymbolResolver.history_chain`), **zero callers**, blocked on real ISIN/rename data |
| D-12 | Delisting/suspension unhandled → stale LTP shown as live P&L | Code complete and **the one call site that exists** (`cycle.py:115`) is correctly guarded — but inert, since nothing ever calls `set_tradability()` |
| D-13 | Mergers/demergers, relisting, SME/BE/EQ series transitions | `apply_merger()` written, **zero callers** |
| D-14 | Intraday price-band changes, trading halts, exchange outages | `TradingHalt`/`active_at()` written, constructed only in tests |
| D-15 | Auction/pre-open data semantics; muhurat session behaviour | `filter_session_bars()`/`is_muhurat()` written, **zero callers** — session-phase gating (`price_is_executable`) is separate and does have a caller |

### 5.4 Ingestion quality — **DONE** — every live tick passes `TickGate` before an indicator sees it

D-16 duplicate quotes · D-17 out-of-order ticks · D-18 sequence numbers · D-19 clock sync · D-20 bad/negative/zero price validation · D-21 vendor timestamp normalisation · D-22 data-quality score · D-23 missing/partial candle semantics · D-24 bhavcopy EOD reconciliation (FR-107, declared, never built) · D-25 fundamental restatement handling.

### 5.5 Redis — **CLOSED 2026-09-08** (was HIGH · OPEN, "zero references")

That claim was already stale by the time this register was written: `data/cache.py` (908 lines) implements a real `Bus` with `RedisBackend`/`InProcessBackend` — read-through cache keyed by candle bucket, pub/sub, and a Lua-script sliding-window distributed rate limiter — degrading to in-process (with a logged warning) when Redis is unreachable, exactly the "still runs, honest about it" pattern the rest of this repo uses for Postgres. `get_bus()` is called at startup, and `middleware.py` already used `bus.allow()` for rate limiting.

**What was still missing, found by tracing callers rather than reading the module**: `bus.publish("ad:quotes", snapshot)` ran on every tick, and **nothing in the codebase ever called `bus.subscribe()`** — the exact §0a failure pattern (a real, tested module, wired to nothing) recurring in a module written specifically to prevent it. The WS hub delivered quotes/alerts/picks/progress by calling `hub.broadcast()` directly, in-process only; a second gateway worker would never see another worker's ticks.

**Fix:** every call site that used to call `hub.broadcast()` directly (`quotes`, `portfolio.health`, `agent.progress`, `picks.updated`, `research.ready`, and the in-app notification channel) now goes through a single `_ws_broadcast(channel, payload, user_id=None)` in `api/app.py`, which publishes to one bus channel (`ad:ws`); a `_ws_relay_loop` background task, subscribed *before* the quote loop can publish anything, is the only thing that calls `hub.broadcast()`. This holds with zero Redis configured — `InProcessBackend.subscribe` is a plain `asyncio.Queue`, so the relay loop is load-bearing even single-process — and generalises correctly to N workers once `REDIS_URL` is set: each worker's own relay delivers to its own local clients exactly once. The per-user addressing guarantee (§0b — an addressed frame skips the shared replay buffer) was preserved through the extra hop deliberately, not by accident: `user_id` rides in the published message and is threaded back into `hub.broadcast()` on the receiving end.

Tests in `tests/test_ws_endpoint_live.py` prove the round trip end-to-end (publish → bus → relay loop → `hub.broadcast`), for both a plain and an addressed frame, with no direct call between the two ends — the previous code had no test here because there was no working path to test.

### 5.6 Database — **CORRECTED 2026-09-08: mostly already done, badly stale**

This whole section was wrong. `db/migrations/002_constraints.sql` (present since before this register was written) already implements nearly every item on the original list, verified by reading the migration and tracing each piece's real caller — not by trusting a comment:

| ID | Original claim | Status |
|---|---|---|
| DB-1 | Missing foreign keys on most tables | **DONE** — FKs on `recommendations→analysis_runs`, `positions→users`, `position_health→positions`, `notifications→users`, `channel_identities→users`, `corporate_actions→scrip_master` (added `NOT VALID` then validated, so an existing table with legacy rows doesn't block the migration) |
| DB-2 | No indexes for high-volume query paths | **DONE** — one index per named hot path: candles/indicators by (symbol, tf, ts), open positions by user, position health time series, recommendation/outcome lookups, news by symbol and by materiality, deliveries by status |
| DB-3 | No partitioning beyond the candles hypertable | **DONE** for what's actually declared — retention policy + continuous aggregate on `candles` |
| DB-4 | Raw SQL, no Alembic versioning | **A deliberate choice, not a gap** — `schema_migrations` + `MigrationRunner` (`data/retention.py`) is a real, working, checksum-verified migration runner; nothing here calls for Alembic specifically |
| DB-5 / DB-6 | No transaction boundaries / no optimistic-lock fields | **DONE** — `version` column + `bump_version()` trigger on `positions` (and columns on `notification_prefs`/`users`) |
| DB-7 | No soft-delete policy | **DONE** — `deleted_at` on `users`/`positions` |
| DB-8 | No audit-history tables | **DONE** — `audit_log`, append-only (a trigger refuses `UPDATE`/`DELETE` on it) |
| DB-9 | Retention stated but no jobs implemented | **DONE, but manual** — both a SQL `purge_expired_data()` function *and* a separate, more complete Python `RetentionService.purge()` (which also honours `LegalHold`s the SQL version doesn't) are real and wired to CLI commands in `cli_extra.py`. Neither runs on a schedule — same "manual `alphadesk nightly`" pattern already disclosed for §8.3's MLOps loop, not a new gap |
| DB-10 | `recommendations` has no immutability guarantee | **DONE** — a trigger raises on any `UPDATE`/`DELETE` |
| DB-11 | `agent_outputs.payload` has no schema-version enforcement | **DONE** — `payload_schema_version` column with a `CHECK` constraint |
| DB-12 | No unique constraint preventing duplicate recommendation snapshots | **DONE** — `uq_reco_run_symbol` |
| DB-13 | No tenant/user isolation policy | **DONE** — Postgres row-level security enabled on `positions`/`notifications`, policies scoped to `current_setting('alphadesk.user_id')` (or an admin role) |

**DB-13's RLS is very likely inert, and the specific way it's inert matters.** Grepped the whole backend: nothing anywhere calls `set_config`/`SET .../alphadesk.user_id` — the session variable both policies read is never written by the application. And the migration only runs `ENABLE ROW LEVEL SECURITY`, never `FORCE ROW LEVEL SECURITY` — by Postgres's own default, RLS does not apply to a table's owner, and the app's connection role is essentially certain to be that owner (it is what runs the migrations). Two gaps that happen to cancel each other's visible symptom: if the app's role were *not* the owner, this would be an outage (every query on `positions`/`notifications` would return zero rows, since the unset session variable makes the `OR` clause false); because it *is* the owner, RLS silently does not apply at all, and the queries return everything unfiltered — the exact "reads as present in review, does nothing in production" pattern this repo has been burned by before (§0a, api/contracts.py). **Not a live data leak today**: real per-user isolation is enforced at the application layer and already fixed and tested (§0b — `positions.user_id`/`notifications.user_id` scoping in the service/store code, independent of RLS). This makes DB-13 a redundant, currently-theatrical second layer rather than the only guard — worth wiring properly (set the GUC per request/transaction, add `FORCE`) precisely because defense-in-depth is only real if the second layer actually runs, but not an emergency the way the original §0b finding was. Not fixed this pass: needs a live Postgres to verify behaviourally, and every Postgres-path test in this suite already skips on this build machine (§13, T-10).

---

## 6. Auth & multi-user — **was BLOCKER · now closed, see §0b**

**Entirely absent.** `grep -rn "jwt|authenticate"` returns zero hits.

A-1 no authentication · A-2 no RBAC · A-3 no per-user data isolation (positions, notifications and memory are global) · A-4 no registration/verification/password reset · A-5 no account deletion or export · A-6 no broker-connection management · A-7 no session management · A-8 no per-user LLM cost budget (FR-510) · A-9 no admin APIs.

---

## 7. Notifications — **HIGH · PARTIAL**

| ID | Gap | Status |
|---|---|---|
| N-1 | Trigger engine, state-transition firing, dedup, throttle, quiet hours | **DONE** — `test_notify.py` |
| N-2 | Dispatcher with per-channel independence, retries, dead-letter | **DONE** |
| N-3 | Email/Telegram/Webhook channel classes | **WRITTEN BUT NEVER REGISTERED** — only `InAppChannel` is wired in `app.py` |
| N-4 | Web Push (VAPID keys, `sw.ts` service worker) | **Was overclaimed, actually fixed 2026-09-08.** "VAPID in the dispatcher" was true but misleading: `WebPushChannel.send()` built a payload, appended it to an internal list, and logged a debug line — no `pywebpush` call, no HTTP request, nothing ever reached a browser, and there was no test that would have caught it (zero tests referenced `WebPushChannel` before this). A CRITICAL alert is supposed to survive a closed tab specifically *because* of this channel; the guarantee silently did not exist. Fixed: real VAPID-signed send via `pywebpush`, run off the event loop thread (blocking `requests` call), addressed the same way `hub.broadcast` is (one subscriber if `note.user_id` is set, every subscriber for a desk-wide notice). Ten hermetic tests in `tests/test_web_push.py` (mocking `pywebpush.webpush`, never a real push service). **Also fixed the same day, not left open**: subscriptions used to live only in `WebPushChannel.subscriptions`, an in-memory dict — a restart silently dropped every one, the same class of bug §0c already fixed for preferences/identities/rules, just not extended to this one. Migration `005_push_subscriptions.sql` adds the table, both store backends implement `save/get/delete_push_subscription`, and `WebPushChannel.load()` rehydrates at startup exactly like `IdentityStore`/`PreferenceStore`/`RuleStore` do — including degrading to an empty working set (never raising) if the store is unreachable. A 404/410 retirement now deletes the persisted row too, so a dead endpoint does not come back on the next restart (verified directly: `test_a_retired_dead_subscription_does_not_come_back_after_a_restart`) |
| N-5 | `notification_prefs` persistence | **DONE** — migration 003, write-through, rehydrated at startup (§0c) |
| N-6 | `channel_identities` + double opt-in verification | **DONE** — tokens survive a restart, single-use enforced by a unique index |
| N-7 | Custom alert rules (FR-929) | **DONE** — `alert_rules` table, owner-scoped |
| N-8 | Scheduled digests (FR-911: 08:45 / 12:30 / 16:15) | **DONE** — slots persist per user |
| N-9 | Bounce handling, invalid push-token cleanup, provider failover | **PARTIAL, 2026-09-08.** Invalid-push-token cleanup done as part of the N-4 fix: a 404/410 from the push service retires that subscription immediately without failing the delivery to anyone else subscribed (`tests/test_web_push.py::test_a_410_retires_the_subscription_without_failing_the_send`, `::test_one_dead_subscription_does_not_block_delivery_to_the_others`). Email/webhook bounce handling and cross-provider failover remain open |
| N-10 | ~~Per-user timezone (hard-coded `Asia/Kolkata`)~~ | **Corrected 2026-09-08: already done.** `UserPreferences.timezone` is a real per-user field (`Asia/Kolkata` is the default, not a hard-code — a user can set any IANA zone), settable via `PATCH` in `api/notify_routes.py`, and both quiet-hours (`in_quiet_hours`) and digest firing (`due_digest`) compute against `prefs.local_now()`, not a global constant |
| N-11 | Template versioning, localisation | LOW |
| N-12 | CRITICAL delivery SLA vs best-effort not distinguished; no escalation after all channels fail | **Corrected 2026-09-08: half of this is already done.** `api/app.py::_dispatch` checks exactly this — `note.severity == "CRITICAL" and not any(delivered)` — and records it in `EscalationLog` (`notify/preferences.py`), which logs at ERROR, and is queryable/acknowledgeable via `GET/POST /api/notifications/escalations`. **Still open**: `EscalationLog.records` is in-memory only, the same class of bug this session's N-4 fix just closed for push subscriptions — a restart silently drops the outstanding-escalations list, which is itself an accountability record, not just working state. No formal SLA (delivery-within-N-seconds) distinguishes CRITICAL from best-effort either; today it's "escalate after the fact," not "guarantee within a bound" |

---

## 8. ML & the learning loop

### 8.1 Done — **verified**

GARCH(1,1) with MLE fit and mean-reverting forecast · isotonic calibration · average-linkage correlation clustering · robust-MAD anomaly detection · multi-timeframe trend · purged walk-forward CV with embargo · champion/challenger promotion · Beta-Binomial shrinkage on agent weights · path-walk outcome scoring · point-in-time backtest with look-ahead tests. *(`test_advanced.py`, `test_training.py`, `test_scoring.py`, `test_backtest.py`)*

**Minor `0.0`-vs-`None` instance found 2026-09-08, not fixed, lower severity than §9.4's — noted for the record.** `algo/forensics.py::standardised_unexpected_earnings` returns `0.0` (not `None`) when fewer than 4 quarters of surprise history exist, and `cycle.py` passes it straight through as the default for any symbol without one (`surprises.get(symbol, 0.0)`). `run_forensics` already gets this right for `m_score`/`z_score` two lines away (`m if not m.missing else None`) — `sue`/`drift` are the odd ones out in the same function. Because `earnings_drift_signal` also short-circuits to `direction="none", strength=0.0` for `abs(sue) < 0.5`, the practical effect is a stock with no earnings-surprise history silently reads as "no post-earnings drift" rather than "unassessed" - a real inconsistency, but a quieter one than §9.4's: `sue`/`drift` are internal composite-score inputs with **no frontend consumer** (grepped: zero matches in `frontend/src`), so nobody reads a fabricated confident number off a screen the way the portfolio VaR bug allowed.

### 8.2 Open

| ID | Gap | Severity |
|---|---|---|
| M-1 | ~~**LightGBM never wired**~~ — **corrected 2026-09-08: already done, by design, not a gap.** `algo/gbdt.py` uses real LightGBM when the optional `pip install -e ".[ml]"` extra is present, and a genuinely equivalent tree booster otherwise (histogram-binned splits, depth-wise growth, L2, shrinkage, early stopping — not logistic regression). Wired into `algo/training.py::gbdt.build_ranker()`, gated on a minimum row count. LightGBM itself is not installed in this environment (confirmed: `import lightgbm` fails), so training runs on the fallback booster here — that's the documented, intended degrade path, matching this project's "free resources only" stance, not an unwired feature | — |
| M-2 | Overlapping-label handling (a 1m horizon overlaps the next call on the same symbol) | HIGH — **investigated 2026-09-08, confirmed genuinely open, not attempted.** `algo/training.py::purged_walk_forward`'s embargo only protects the train/test fold boundary; it does nothing about two overlapping-horizon labels on the same symbol *both landing in the training set*, which is the actual López de Prado concern M-2 names. A correct fix is sample-uniqueness weighting (or sequential bootstrap), which needs each label's [decision_date, resolution_date] interval; tracing `build_dataset`'s input confirmed `symbol` reaches it but left decision-date/horizon availability at that exact point unconfirmed — deliberately stopped there rather than half-implement a CV-correctness feature on an incompletely-traced data shape. Worth a dedicated pass with its own tests (a hand-built example with known overlap, asserting the computed uniqueness weights), not a bolt-on |
| M-3 | Class imbalance handling | MEDIUM |
| M-4 | Feature missing-value policy | MEDIUM — **CLOSED 2026-09-08.** `algo/training.py::RankerTrainer.build_dataset` did `float(r["features"].get(f, 0.0))` for every feature named in `FEATURES`, which includes `roce`, `debt_equity`, `pe_rel_sector`, `rev_growth` — fields the real yfinance adapter's own code documents as frequently `None`. A missing value silently became a specific, fabricated, misleadingly positive number — `debt_equity=0` reads as "no debt" — trained into the model as if it were measured. Same anti-pattern as §9.4's VaR bug, on a different function. **Fixed**: a missing feature is now imputed with that feature's own median across the rows where it *was* measured for that training call, computed and logged per feature (`"training feature 'debt_equity' missing on N/M rows..."`), not a universal `0.0` — this also stops the missing rows from dragging every other row's implicit feature scale toward zero. Two new tests: a missing value is imputed with the real median (not zero), and a fully-measured dataset is untouched by the change |
| M-5 | Feature/dataset/model versioning and artifact storage | MEDIUM |
| M-6 | Model rollback and approval gates | MEDIUM |
| M-7 | Explicit production-vs-backtest parity test | HIGH |
| M-8 | Feature-leakage test suite (beyond the causality test already present) | HIGH |
| M-9 | Data-quality gate before training | MEDIUM |
| M-10 | Explainability surfaced to users | LOW |

### 8.3 The MLOps loop — **HIGH · PARTIAL**

Prediction → outcome → evaluation exists and is tested. **Drift detection → automatic retrain trigger does not.** Today it is a manual `alphadesk nightly`.

Missing: AUC/Brier drift thresholds, feature-distribution drift (PSI), automatic retrain scheduling, retrain-failure fallback, shadow-mode evaluation before promotion.

**Explicitly not RL.** Supervised is correct here: labels are clean (target-before-stop), there is no sequential decision problem, and no policy to optimise. A wrong prediction is simply another training row. RL would add an environment, a reward model and enormous variance for no gain.

### 8.4 Cold-start ladder — **MEDIUM · OPEN**

The spec says "factor composite until ~1,000 outcomes", but the promotion path is not formalised:

> factor-only → ML **shadow mode** (scored, not used) → ML **candidate** (blended weight) → **champion** (primary), with a documented rollback trigger at each step.

---

## 9. Backtest & recommendation semantics

### 9.1 Execution simulation — **PARTIAL, corrected 2026-09-08 — was more done than tracked, and one piece is less done than tracked**

`services/execution.py` implements this whole section — B-1 (entry slippage), B-2 (gap-through-stop), B-3 (partial fills), B-4 (liquidity caps), B-5 (position limits), B-7 (delisting/suspension), B-8 (versioned cost schedule via `COST_SCHEDULE_VERSION`), B-9 (a `ReplayConfig`-style reproducibility snapshot) — and is in `test_no_dead_modules.py`'s `LOAD_BEARING` registry. **Verified by tracing callers, not by reading the module** (§0a's own lesson, applied here):

| ID | Gap | Status |
|---|---|---|
| B-1 | Entry-fill rules / slippage | **DONE and wired** — `resolve_exit()` is called from `services/scoring.py::evaluate_path`, which `backtest.py` uses for every trade |
| B-2 | Gap-through-stop | **DONE and wired** — same call; `BacktestTrade.gapped_through_stop` is populated from it |
| B-6 | CA timing during replay | **DONE 2026-09-08** — see §5.2 |
| B-3, B-4 | Partial fills, liquidity constraints on size | **WIRED 2026-09-29 (slice).** `Backtester.run` calls `simulate_partial_fill` on the first forward bar at the 5% participation cap; `BacktestTrade` records `desired_qty/filled_qty/partial`; a zero fill is counted in `BacktestResult.unfilled` and is not a trade; `summary()` reports `partial_fill_rate_pct`/`unfilled_orders`. Tests: `test_backtest.py` (partial cap, zero-liquidity refusal, ample-liquidity null). **Not done:** worked-over-several-bars fills; returns are per-share % so a partial fill is flagged, not size-weighted. **Also found:** `entry_fill` (B-1's entry half) has test-only callers - B-1 above is only half wired (TRACKER A11) |
| B-5 | Position limits during replay | Not found wired; unverified beyond the sizing cap in §9.3 |
| B-7 | Delisted/suspended treatment | Present in `execution.py` (`# B-7`); caller not traced this pass |
| B-8 | Cost-schedule versioning | **DONE** — `COST_SCHEDULE_VERSION` constant, dated |
| B-9 | Random-seed / config snapshot for reproducibility | Present in `execution.py` (`# B-8 / B-9`); caller not traced this pass |

> **B-2 was the sharpest of these and is now fixed and confirmed wired**, not just written: a stock gapping ₹100→₹80 through a ₹95 stop books at ₹80, not ₹95.

### 9.2 Recommendation contract — **MEDIUM · OPEN**

R-1 no formal definition of BUY / ACCUMULATE / WATCH / AVOID beyond the numeric thresholds in code · R-2 no minimum-confidence publication gate · R-3 no stale-data publication veto · R-4 no minimum data-completeness threshold · R-5 no explicit "data unavailable" state · R-6 market-closed semantics undefined · R-7 recommendation horizon vs dossier freshness can conflict.

### 9.3 Position sizing — **CLOSED 2026-09-08** (was HIGH · PARTIAL)

`algo/risk.py::build_profile` — the function every recommendation's `suggested_qty` actually comes from — used to run the naive formula: `qty = (capital × risk_pct) / (entry − stop)`, entry/stop rounded to paise (not the NSE ₹0.05 tick), capped at 20% of capital.

**Wired to the real implementation that already existed and was unused**: `size_position()` + `SizingConstraints` (lot size, tick-size rounding, a minimum order quantity, an ADV-participation liquidity cap, a circuit-band check on the stop) was tested in isolation, called by nothing — found the same way as B-3/B-4: the module had a live caller (`resolve_exit`), so the blanket dead-module check passed while this specific function sat unused.

**Found and fixed along the way**: `size_position`/`SizingConstraints`/`round_to_tick`/`liquidity_capped_quantity` lived in `services/execution.py` with zero internal `alphadesk` imports of their own — the same misplacement `agents/contracts.py` had (pure, dependency-free arithmetic sitting in a layer above where it's consumed). Relocated into `algo/risk.py`, where `build_profile` already lives; `services/execution.py` re-exports them so `simulate_partial_fill` and the existing test suite keep working unchanged.

**Wired into all three live call sites** (`services/cycle.py`, `mcp_servers/handlers.py` ×2, `mcp_servers/market_data.py`), threading through the real `ScripStatus.avg_turnover_20d` each already computes for `impact_cost` — converted from currency turnover to a share-volume estimate via `turnover / price`, real arithmetic on real data, not a fabricated figure — so the ADV cap is genuinely reachable, not just accepted-and-ignored. `services/backtest.py`'s call site deliberately was not given a `status` (would mean an extra `scrip_status()` call inside the backtest's hot loop for a cap that only ever matters at the margin); `size_position` degrades to "no ADV cap" exactly as designed when none is supplied.

**Verified, not assumed**: switching from paise to tick rounding changed exactly one thing in the full suite — a test whose tolerance was tighter than a half-tick, now widened with the reason recorded in the test itself. Three new tests confirm tick rounding, that a low-turnover name gets its size capped, and that omitting `status` reproduces the old unconstrained behaviour exactly.

**Deliberately still not wired**: `available_cash` and `existing_quantity` netting — nothing in this codebase tracks a live cash balance (needs the broker-connection feature in §6/D-1, itself out of scope while there is no order-placement path). Wiring those with fabricated inputs would be fitting the mock, not fixing the gap.

**Still genuinely open**: minimum order quantity beyond `size_position`'s own `min_quantity=1` default, overnight gap-risk haircut — neither appears in `size_position()`.

### 9.4 Risk engine — **MEDIUM · PARTIAL**

Historical VaR/CVaR, beta, correlation, concentration and drawdown are implemented. Missing: parametric VaR assumptions documented · stress-test methodology · liquidity-risk methodology · gap-risk treatment · event-risk sizing · correlation fallback on short history · zero/invalid price protection · **portfolio-level max-loss kill switch**.

**Found and fixed 2026-09-08, real bug, not just a gap:** "correlation fallback on short history" and "zero/invalid price protection" were listed as *missing behaviour*; what was actually there was *wrong* behaviour, one line up the severity scale. `services/portfolio.py::risk()` had zero test coverage and, below 20 days of overlapping return history across the book, returned `var_95=cvar_95=max_drawdown=0.0, beta=1.0` — a thin-history portfolio read as the single safest book on the desk, with no warning, the exact `0.0`-instead-of-`None` failure this project's own rules exist to prevent. Fixed: `historical_var()` now returns `(None, None)` below 20 observations instead of `(0.0, 0.0)`; `PortfolioRisk.var_95/cvar_95/beta/max_drawdown` are now `float | None`; the insufficient-data path sets all four to `None` and appends an explicit warning naming how many days were available; `mcp_servers/handlers.py::compute_var` carries the same fix. Frontend (`Portfolio.tsx`, `Dashboard.tsx`, `lib/api.ts`) updated to render "insufficient history" instead of a fabricated number, verified with `npm run typecheck`. Three new tests in `tests/test_portfolio_risk.py`, including the null case CLAUDE.md's own testing section calls out by name.

**Partially addressed 2026-09-08 — the visibility half, deliberately not the automatic half.** A new `max_drawdown_warning_pct` setting (default 15%) makes `PortfolioService.risk()` append an explicit warning when the book's drawdown crosses it — using the `None`-aware `max_drawdown` the fix above just made trustworthy. This is *only* a warning: `api/app.py::engage_kill_switch` stays exactly as manual as its own docstring says it should be (*"deliberately not automatic... a metric ticking back over the line proves nothing"*) — an automatic halt here would defeat that same reasoning by a different route, so this gives a human the number to act on, not a trigger that acts for them. New test asserts both halves: the warning fires, and nothing gets auto-halted. **Still open**: stress-test/liquidity-risk/gap-risk/event-risk methodology, parametric VaR assumptions documentation.

---

## 10. Agents

| ID | Gap | Severity | Status |
|---|---|---|---|
| AG-1 | ~~Only `market-data` has real MCP handlers~~ | HIGH | **DONE** — consolidated to 2 servers, 50 tools, every one with a handler |
| AG-2 | No schema-version migration strategy for agent contracts | MEDIUM | See the `agents/contracts.py` finding below |
| AG-3 | Prompt versioning, storage and rollback | MEDIUM | See the `agents/contracts.py` finding below |
| AG-4 | Per-tool-call timeout (only whole-agent deadline exists) | MEDIUM | **CLOSED 2026-09-08.** `mcp_servers/runner.py::dispatch()` now wraps every async handler in `asyncio.wait_for(..., timeout=settings.mcp_tool_timeout_seconds)` (new setting, default 45s — comfortably above `fetch_document`'s own worst case), converting a timeout into a plain `TimeoutError` that `serve()`'s existing `except Exception` handler already turns into a normal MCP error response, no protocol change needed. Two new tests (`test_a_hanging_tool_is_cut_off_at_its_deadline`, `test_a_fast_tool_is_unaffected_by_the_deadline`). Also fixed in the same investigation: `ScopedClient.call()` was a plain `def`, not `async def`, and called `handler(**kwargs)` without awaiting — harmless against the synchronous tools it was tested against, but would have silently handed back an un-awaited coroutine for any of the *now-async* handlers (`research.fetch_document`/`web_search`, this session). Had zero production callers, so the fix was cheap and safe: made it `async def`, awaits when the result is awaitable. Updated 5 existing test call sites, added a new one proving an async handler is actually awaited |
| AG-5 | Agent-level circuit breaker | MEDIUM | **CLOSED 2026-09-08.** `CircuitBreaker` existed, tested, with no caller (see §10.1). Wired one per provider onto `agents/base.py::LLMClient` — the actual, single chokepoint every analyst/chief/critic/research call already goes through via `get_llm().complete_json()` — using the class's own sensible defaults (5 consecutive failures opens it, 60s reset window, matching its own docstring's "a dead vendor is retried by five analysts on fifteen symbols every cycle" scenario exactly). A tripped circuit fails fast with a clear reason, without spending a timeout on a call that was never going to succeed; a single isolated failure does not trip it; a success resets the failure count. Per-provider rather than per-agent-role, since a provider outage is the real failure domain — two roles sharing a provider already share one client. Three new tests in `test_llm_providers.py`. Not yet exposed via any status endpoint — the breaker's own `to_dict()` would be a natural fit for whatever surfaces provider health, not built this pass |
| AG-6 | Deterministic replay of a past agent decision | HIGH | See the `agents/contracts.py` finding below — **investigated 2026-09-08, confirmed genuinely interdependent with AG-3, not a standalone wire-in.** `DecisionRecord` (the thing that would need to be stored per decision) requires `prompt_version`/`prompt_checksum` from `PromptRegistry` — also unwired. Storing `evidence_hash` alone, without prompt versioning, would answer "did the input data change" but not "did the decision itself change", which is what AG-6 actually asks for. It would also need a replay *endpoint* that reconstructs a historical `EvidencePack` at a past `as_of` (point-in-time adapter queries already support this) to compare against — without one, a stored hash is itself another "recorded, nothing reads it" instance. Two dependencies plus a consumer is a real feature, not a fix; not attempted this pass |
| AG-7 | Conflicting evidence-ID resolution | MEDIUM | **CLOSED 2026-09-08.** `resolve_conflicting_facts` wired into `algo/evidence.py::build()` alongside `cap_facts`, right at pack construction: dedupe, then cap. A no-op in practice today — no agent's `AGENT_FACTS` entry grants two categories whose branches emit the same metric name — but that is exactly why it matters as a guard: a future change that does overlap two categories must not silently hand an agent two contradictory values for one metric. Test proves `build()` genuinely calls it, not just that it works standalone |
| AG-8 | Critic: no persisted output, no accuracy measurement, no defined behaviour on failure | MEDIUM | **Corrected 2026-09-08: two of three already done.** "No defined behaviour on failure" is wrong — `agents/critic.py::critique()` always runs the deterministic `algo_critique()` first, and the LLM path can only add to the penalty, never replace it; an `LLMUnavailable`/`ValueError`/`KeyError` falls back to the deterministic result and logs, never crashes the cycle. "No persisted output" is also wrong at the summary level — `cycle.py` saves `critic_concerns`/`critic_penalty` directly on the `Recommendation` row. **Genuinely still open**: no accuracy measurement — nothing correlates a critique's severity/penalty with the symbol's actual subsequent outcome, so there is no way to know whether the critic's demotions are calibrated or just noise |
| AG-9 | Evidence packs: no schema version, no max-fact cap, no fact-priority algorithm, no freshness threshold, no evidence hash for replay | MEDIUM | **The fact-cap piece CLOSED 2026-09-08** — see §10.1: `cap_facts`/`fact_priority` are wired into `algo/evidence.py::build()` now, the actual construction point of every `EvidencePack`, verified by a test that the pack is genuinely trimmed through them, not just that the functions work standalone. In wiring it, found and fixed a real architectural violation it would otherwise have caused: these functions lived in `agents/contracts.py`, and `algo/` is forbidden from importing `agents/` (`test_architecture.py::test_deterministic_layers_never_import_the_llm`) — moved `cap_facts`/`fact_priority`/`resolve_conflicting_facts`/`drop_stale_facts`/`evidence_hash`/`MAX_FACTS_PER_PACK`/etc. into `algo/evidence.py` itself (where they are pure, deterministic, and belong), `agents/contracts.py` now re-exports them so nothing importing from there breaks. **`drop_stale_facts` was checked and found not to apply**: every fact in a pack currently shares one `as_of` timestamp (`ind.ts`), so a staleness filter comparing facts against that same timestamp can never find anything stale — wiring it would be decorative, not fabricating relief from a gap that doesn't fire under today's data shape. **Evidence hash/schema version/dossier-to-facts-mapping (AG-6, AG-11) remain unwired** — see §10.1. Related, separately confirmed: `data/store.py::save_agent_outputs()` (full per-agent `AgentVerdict`) and its `agent_outputs` table also have zero callers; the cycle only persists a thinner score-only summary (`Recommendation.agent_breakdown`) |
| AG-10 | Memory citations do not carry `src`/`as_of` the way facts do | LOW | **CLOSED 2026-09-08.** `MemoryItem` now has `src`/`as_of` fields, populated in `memory/writer.py::MemoryReader.for_symbol` via `MemoryProvenance.as_citation()` — real data, not a placeholder |
| AG-11 | Research dossier facts are not mapped into the fact-ID space | MEDIUM | **Investigated 2026-09-08, confirmed larger than originally scoped.** `dossier_to_facts()` is real and correctly designed (uncited dossier claims are dropped, matching the citation-only rule everywhere else) — but tracing its would-be caller found `services/cycle.py` has **zero references to "dossier" at all**. This is not "dossier facts aren't mapped to fact IDs", it is "the research dossier never reaches the recommendation cycle in any form" — a user can trigger `POST /api/stocks/{symbol}/research` and get a real dossier with citations and a quality score back, and it has no influence whatsoever on the BUY/ACCUMULATE/WATCH/AVOID the cycle actually produces. Wiring it needs cycle.py to fetch a stored dossier per symbol (dossiers today live in `api/app.py`'s in-process `STATE` dict, not reachable from a `services/cycle.py` run that might not even have an HTTP app around it, e.g. the CLI path) and merge `dossier_to_facts()`'s output into the pack without colliding with the `f1, f2, ...` id space already in use. A real, standalone feature integration - not attempted this pass |
| AG-12 | Memory: no poisoning detection, no provenance chain, no statistical-significance test before supersession (see C-3) | HIGH | **CLOSED 2026-09-08.** The statistical-significance part (C-3) was already genuinely done (`memory/writer.py::_overturns()`). Provenance and poisoning detection are now wired too: the writer records which specific outcome IDs each belief rests on in `agent_memories.supporting_run_ids` — a column that has existed since migration 001 with nothing ever writing to it — and the reader reconstructs `MemoryProvenance` per memory and runs `detect_memory_poisoning` on it, logging a warning for a memory with no recorded provenance, a single repeated source, or confidence exceeding what its evidence count supports. Both Postgres and in-memory store backends updated; four new tests including a full writer→reader round-trip. **Known, disclosed limitation**: the "rapid flip" signal (a belief reversing shortly after being established) never fires - it needs to know what a memory *superseded*, which requires tracking the reverse of `superseded_by` at read time, not attempted this pass, so this one signal stays silent rather than being faked |
| AG-13 | User-memory inference has no consent/privacy policy | HIGH | See the `agents/contracts.py` finding below — with a caveat: no code anywhere writes a `type="user"` memory today (the writer only ever produces `episodic`/`procedural` from verified outcomes), so this may be a consent framework built ahead of the feature it would govern, not behind it |

### 10.1 The `agents/contracts.py` finding — the largest single gap surfaced this session

`agents/contracts.py` is 676 lines, has its own test file (`tests/test_contracts.py`, title: *"Agent contract tests (GAPS AG-2 … AG-13)"*), and implemented real, tested, well-designed solutions for **ten** distinct AG-series items at once (AG-2, 3, 5, 6, 7, 9, 10, 11, 12, 13), entirely disconnected from the system when found. **Five are now wired** (AG-5, AG-7, AG-10, AG-12, and the fact-cap half of AG-9); **five are not** (AG-2, AG-3, AG-6, AG-11, AG-13), for the reasons given in each one's own row above:

| Provides | Addresses |
|---|---|
| `migrate_agent_output`, `validate_schema_version`, `CURRENT_SCHEMA_VERSION` | AG-2 |
| `PromptVersion`, `PromptRegistry` | AG-3 |
| `CircuitBreaker`, `BreakerState` — **wired 2026-09-08** into `agents/base.py::LLMClient`, one per provider; `BreakerRegistry` still unused (not needed for a per-instance breaker) | AG-5 |
| `DecisionRecord`, `ReplayResult`, `replay_decision`, `evidence_hash` | AG-6, and the replay half of AG-9 |
| `resolve_conflicting_facts` — **wired 2026-09-08** into `algo/evidence.py::build()` | AG-7 |
| `fact_priority`, `cap_facts` (`MAX_FACTS_PER_PACK = 40`) — **wired 2026-09-08**, and relocated to `algo/evidence.py` in the process (see AG-9's row above) | AG-9 |
| `drop_stale_facts` (`DEFAULT_FACT_MAX_AGE`) — checked, does not currently apply (see AG-9's row above); `EVIDENCE_SCHEMA_VERSION` still unused | AG-9 |
| `dossier_to_facts` — checked 2026-09-08, real gap is larger (see AG-11's row above) | AG-11 |
| `MemoryProvenance` (`derived_from`, `evidence_count`, `.as_citation()`) — **wired 2026-09-08** into `memory/writer.py` | AG-10, half of AG-12 |
| `detect_memory_poisoning` (`POISONING_SIGNALS`: single-source, rapid-flip, no-provenance, impossible-confidence) — **wired 2026-09-08**, logs rather than suppresses; rapid-flip stays inert (see AG-12's row above) | the other half of AG-12 |
| `ConsentScope`, `UserMemoryConsent`, `ConsentRegistry` | AG-13 |

**Confirmed by grep, not by trust: `agents/contracts.py` has zero callers anywhere in `alphadesk/` outside its own test file.** Not one class or function from this module is imported by `services/cycle.py`, `api/app.py`, or any file under `agents/` itself. This is the largest instance of §0a's founding lesson found this session — a single module, comprehensively covering nearly half the entire Agents section, entirely disconnected from the system it was built for.

**Why this wasn't wired in the same pass, unlike AG-4's `dispatch()` timeout above**: AG-4's fix was one function, one call site, one clear integration point, testable without touching anything else. This module is different in kind — wiring `CircuitBreaker` correctly means deciding *where* per-agent breakers live and what trips them; wiring `cap_facts`/`evidence_hash` means changing what every analyst actually sees on every cycle; wiring `detect_memory_poisoning` means the memory writer must first start tracking `derived_from` (specific outcome IDs), which it does not do today (only `evidence_count`, a number, not the IDs behind it). Seven integration decisions, each touching a different hot path, is not one fix — it is seven, and each deserves the same trace-first, test-first treatment the rest of this session's fixes got, not seven changes landed at once on trust.

---

## 11. API & WebSocket — **CLOSED** (auth handshake, sequencing, replay, backpressure, rate limits, idempotency, versioning)

The spec labels its API section "selected", and it is. Missing across the board:

**REST:** standard request/response envelope · error format · status-code policy · pagination · filtering/sorting · versioning strategy · idempotency headers · per-endpoint authn/authz · rate limits · timeout policy · correlation IDs · backward-compatibility policy · admin/user/settings APIs · broker-connection API · channel-verification lifecycle API.

**WebSocket:** authentication handshake · authorization · subscribe/unsubscribe schema · heartbeat/ping-pong · reconnect backoff · sequence numbers and replay window · max connection lifetime · per-user connection limits · duplicate handling · ordering guarantees.

---

## 12. Frontend — **HIGH · PARTIAL**

| ID | Gap |
|---|---|
| F-1 | **CLOSED 2026-09-08.** Node is available; `npm run typecheck` (`tsc --noEmit`) passes with zero errors, and `npm run build` (`tsc --noEmit && vite build`) succeeds — 68 modules, valid `dist/`. Verified by actually running both, not by reading the config |
| F-2 | Risk Center page (FR-805) missing — **confirmed still open**, no `RiskCenter.tsx` or equivalent under `frontend/src/pages/` |
| F-3 | Notification preferences UI missing — **confirmed still open**; `pages/Notifications.tsx` exists but is a feed/list view with no quiet-hours, channel, or digest-slot controls |
| F-4 | Service worker / Web Push subscription — **was more broken than "missing": found and fixed 2026-09-08.** `src/sw.ts` and the subscribe flow in `Settings.tsx` were real, but `Settings.tsx` registered the worker at `/src/sw.ts` — a path Vite's dev server can serve directly but a production build never emits (`vite build` produced no `sw.*` file at all in `dist/`, verified by actually building and inspecting the output). Every push subscription would have silently 404'd and failed in the one build that matters. Fixed: `vite.config.ts` now builds `src/sw.ts` as a second Rollup entry, output pinned to `/sw.js` at the site root (not hashed under `assets/`, since a service worker's scope is its own directory) so it can still control the whole app; `Settings.tsx` registers `/src/sw.ts` only in dev (`import.meta.env.DEV`) and `/sw.js` in a build. Confirmed by rebuilding: `dist/sw.js` now exists, self-contained, no unresolved imports |
| F-5 | No systematic error / loading / empty / offline / stale-data states |
| F-6 | No auth-expiry UX |
| F-7 | No accessibility pass (WCAG), no keyboard navigation audit |
| F-8 | No mobile/responsive verification |
| F-9 | No chart virtualisation or performance limit for large series |
| F-10 | No error boundary, no frontend telemetry, no feature flags |
| F-11 | **CLOSED 2026-09-09.** Intraday chart reported "loads slowly, isn't live, then goes static" — the real cause was in the adapter, not the chart: `YFinanceAdapter.stream()` (`adapters/yfinance_nse.py`) priced every symbol in the universe one at a time, synchronously, inside the async broadcast loop — for the real (yfinance) adapter, up to ~150 sequential blocking network calls per tick, which stalled the whole process (not just this loop) long enough that the WebSocket looked dead. Fixed: bounded concurrent pricing via `asyncio.gather` + a `Semaphore(10)`, each call off-thread. Regression test `test_the_stream_prices_the_universe_concurrently_not_one_at_a_time` in `test_yfinance_adapter.py`, confirmed to fail on the pre-fix code (ran fully serial, ~0.60s for 12 synthetic symbols vs. the concurrent bound) via `git stash` |
| F-12 | **CLOSED 2026-09-09.** Research dossier page showed "No summary in this dossier" for every symbol regardless of quality score — `Research.tsx` read `dossier.summary`, `dossier.facts` and `dossier.sources`, none of which the backend's `Dossier.to_dict()` (`agents/research.py`) has ever emitted; the real fields are `thesis`, `bull_case`/`bear_case`/`red_flags`, and `citations`. Real, cited content was always coming back and never displayed. Rewired to the actual schema — thesis as the summary, bull/bear/red-flag lists, citations as sources, plus a stripped-claims panel (the FR-317 uncited-claim guardrail was already computing this and nothing showed it either) |
| F-13 | **CLOSED 2026-09-09.** Picks page told users the desk ranks "the 500-stock desk universe" (`Picks.tsx`, themed-search copy) while the real, verified NSE ticker list the yfinance adapter covers (`adapters/universe.py::_CORE`) has 154 entries — an honest data-coverage limit, not a bug, but the hardcoded "500" claim made a correctly-conservative Top 10 (fewer than 10 names clear every gate on a smaller universe) look broken instead of accurate. Per this repo's own rule against generating outside the real, verified universe, the fix is truthful copy, not a padded ticker list: the two hardcoded "500" references now read the actual `universe_size` the backend returns. `/api/universe`'s `limit=500` request param and doc comments were left as-is (a generous cap, not a claim) |
| F-14 | **CLOSED 2026-09-09.** Portfolio "add a holding" form required typing the average price by hand for every symbol, even though the live price was one field the page already knew how to fetch (`useStream`, already used for existing positions). Added a lightweight `GET /api/stocks/{symbol}/price` endpoint (off-thread `adapter.last_price`, 404 on no price rather than a fabricated number — `test_stock_price_404s_rather_than_returning_a_made_up_number`) and wired the form to debounce-fetch it as the symbol is typed, pre-filling `avg_price` without ever overwriting a price the user typed themselves |

---

## 13. Testing — **CORRECTED 2026-09-08 — "192 tests" was off by a factor of 8**

**1,607 tests pass, 17 skip, 0 fail** as of this session (verified live, repeatedly, not carried over from a stale count) — unusually strong on correctness properties: look-ahead, causality, shrinkage, path-walk, hallucination rejection, permission enforcement, corporate actions, notification transitions, and now also the null-case discipline CLAUDE.md itself calls for (this session added it where it was missing — portfolio VaR, web push, corporate-action backtest wiring).

| ID | Original claim | Status |
|---|---|---|
| T-1 | Prompt-injection tests (nothing to test yet) | **DONE** — `test_mcp_handlers.py`, hermetic, since §4.1 closed |
| T-7 | No security tests | **DONE on paper** — `.github/workflows/ci.yml` runs `test_security.py`/`test_auth.py`/`test_api_auth.py` as a dedicated job, plus `bandit` and `pip-audit`; see §14's caveat — never yet executed |
| T-8 | No backtest regression suite | **DONE on paper** — see §14 |
| T-10 | Postgres path untested | **Addressed on paper, not in practice** — `ci.yml` runs real Postgres+Redis services and asserts zero skips; on *this* build machine the 17 Postgres/Redis-dependent tests still skip, exactly as documented, because neither service is reachable here |
| T-2, T-4, T-9 | Contract tests between services, WebSocket protocol tests, end-to-end browser tests | **Partially stale** — `test_api_contracts.py` and `test_ws_endpoint_live.py`/`test_ws_protocol` are real and substantial; not verified this pass whether they cover everything the original claim implies |

**Genuinely still open**: T-3 (API status-code/error/pagination tests specifically), T-5 (load tests at 5k symbols/10k clients), T-6 (chaos tests — vendor outage, DB loss, Redis loss).

---

## 14. Ops & observability — **CORRECTED 2026-09-08: mostly built, never executed**

Prometheus metrics, histograms, correlation IDs and structured JSON logging are implemented and tested.

| ID | Original claim | Status |
|---|---|---|
| O-1 | No OpenTelemetry distributed tracing | **Mostly done** — `tracing.py::configure_otel()` wires a real OTLP exporter (`opentelemetry-exporter-otlp`, an optional extra, same pattern as LightGBM) and is called at startup (`api/app.py`); degrades to in-process spans when no endpoint is set. UI → API → vendor is not fully chained, but "no OTel" was already false |
| O-6 | No CI pipeline | **A real one exists** — `.github/workflows/ci.yml`: lint, architectural gates (advisory-only enforcement, MCP-handler completeness), a dedicated security-test job, the full suite with real Postgres+Redis services (asserting **zero** skipped tests, closing T-10's concern on paper), frontend typecheck+build, `pip-audit`, `bandit`, `gitleaks` secret scanning |
| O-9 | No model promotion gates in CI | **Done in the same file** — a `model-promotion` job on `main` refuses to let a champion model with AUC below 0.55 pass |
| T-8 | No backtest regression suite (pinned expected outputs) | **Done in the same file** — runs a fixed backtest against `tests/baselines/backtest.json` and fails the build if trades/win-rate/alpha/gap-rate drift, unless the baseline is updated in the same commit |

**The one fact that matters more than all four of those being "done": this is not a git repository.** `git status` in the project root returns *"fatal: not a git repository"* — no `.git`, no commit history, no GitHub remote. `ci.yml` is real, well-designed, and has **never once executed**, on this codebase or any other. Every claim above is "the code that would do this is correct," not "this has been verified to pass" — no different in kind from every other "implemented, not wired" finding in this register (§0a), just one level further out: not merely disconnected from a caller, disconnected from the platform (a running GitHub Actions pipeline) that would ever invoke it. Initializing the repo and pushing it is the actual remaining gap, not writing more YAML.

**Still genuinely open**: O-2 alert thresholds and SLO/SLI definitions · O-3 trace sampling policy · O-4 log retention, PII and secret redaction · O-5 metric cardinality controls · O-7 environment separation/approval gates beyond the branch triggers already in `ci.yml` · O-8 migration deployment ordering and rollback.

---

## 15. Compliance & legal — **HIGH · OPEN**

Disclaimers are present on every screen, in the API and in every notification, and an architectural test proves no order-placement path exists. Beyond that, nothing:

L-1 product classification (research vs advisory under SEBI) · L-2 suitability framework · L-3 user consent capture · L-4 record-keeping policy · L-5 recommendation audit trail retention · L-6 privacy policy · L-7 terms of service · L-8 jurisdiction · L-9 **market-data licensing** — redistribution, display, historical, storage, derived-data rights, attribution. *This one can invalidate the product outright and should be checked before any launch, paid or free.*

---

## 16. What is NOT a gap for this project

Pushing back explicitly, so effort does not go here first.

| Item | Why it is deferred |
|---|---|
| Kubernetes topology, HPA, PDBs, service mesh | Runs as a single process. There is no deployment to tune |
| DR runbooks, RPO/RTO, regional failover | Nothing to recover — the only data is synthetic and regenerable from a seed |
| Cost-per-user, cost-per-cycle modelling | Zero users. LLM budget caps already exist |
| Personas, UX acceptance criteria, A/B framework | No users to segment or test on |
| On-call model, incident escalation, dashboard ownership | No production, no operators |
| Localisation, template i18n | Single market, single language |
| Blue/green and canary deployment | See Kubernetes |

These become real the moment there is a second user or a production deployment. They are not wrong to list — they are wrong to do **now**, ahead of §4.1 and §5.1.

---

## 17. Honest scorecard — **revised 2026-09-08 against verified findings, not carried over**

| Area | Score | Note |
|---|---|---|
| Core architecture | 9/10 | Unchanged — the three-lane split and Evidence Pack contract are genuinely sound, confirmed by tracing the real call graph this session, not just reading it |
| Deterministic engine | 8/10 | GARCH, isotonic, clustering confirmed live; LightGBM correction — it was never "stubbed", it degrades to a real equivalent tree booster by design |
| Correctness discipline | 9/10 | Look-ahead, shrinkage, path-walk and cost tests hold; this session added the null-case discipline (§9.4) where it was missing |
| Data integrity | 6/10 (was 5) | Corporate actions (D-6/7/8/9) all confirmed done, including in backtests now; symbol lifecycle (index membership, ISIN) still genuinely blocked on a real scrip-master feed that doesn't exist |
| Security | 6/10 (was 3) | "No auth at all" was already stale before this session (§0b closed it); this session closed the one live vulnerability (§4.1 SSRF). Still open: all of §4.2 (MFA, CSRF, key rotation, KMS), and DB-13's RLS is real-but-inert |
| ML lifecycle | 6/10 | Training/validation confirmed good; drift → automatic retrain remains manual (`alphadesk nightly`) |
| API/contract maturity | 7/10 (was 5) | §11 was already closed before this session (auth handshake, sequencing, replay, rate limits) |
| Testing | 8/10 (was 7, "192 tests") | **1,607 tests pass, 0 fail, 17 skip** — the "192" figure was stale by a factor of 8. A real CI pipeline exists (below) |
| Frontend | 6/10 (was 4) | Build and typecheck both verified clean this session (were never actually run before); Web Push fixed end-to-end. Risk Center and notification-prefs UI still don't exist |
| Ops | 5/10 (was 4) | OTel tracing and a comprehensive CI pipeline both exist, in more depth than documented — see the caveat below before reading this as progress |
| Compliance | 2/10 | Unchanged — disclaimers only, and this is not code work |
| **Validated on real data** | **0/10** | Unchanged. yfinance now verified to return real, current data (§5.1) — but a working connection is not a validated track record |
| **Version-controlled at all** | **0/10 — new, found 2026-09-08** | **This is not a git repository.** No `.git`, no commit history, no remote. `.github/workflows/ci.yml` is a real, comprehensive pipeline — lint, architectural gates, security scans, the full suite against real Postgres/Redis, a pinned backtest regression, model-promotion gates — and it has **never executed once**, because there is nothing for GitHub Actions to trigger on |

**Overall production readiness: still ~3/10** — not because less was found than expected, but because the two facts that outrank every gap above are unchanged by anything fixed this session: nothing has touched real market data, and now, additionally documented: none of this has ever been committed anywhere. A great deal of the work this register originally called "missing" turned out to already exist — CI, OTel, the backtest regression suite, security tests — but existing on disk and having ever run are different claims, and this session could verify only the first for most of them.

The correct next move is unchanged in spirit and now has a concrete first step ahead of it: **initialize the repository and push it** — not because that closes a gap in the trading logic, but because every other verification this register asks for (a green CI run, a real Postgres test pass, a security scan that actually executed) is blocked on it existing somewhere `git` can see.

---

## 18. Definition of done per tier

**Tier 0 complete when:** a hostile URL cannot reach an internal address or inject instructions into a dossier; the spec contains no claim the code does not support; and one full analysis cycle has run end to end on live NSE data.

**Tier 1 complete when:** two users can log in and see only their own data; all 11 MCP servers answer real calls; a CRITICAL alert is delivered to email and Telegram with a recorded delivery status; and a model retrains automatically when drift is detected.

**Tier 2 complete when:** every endpoint has a documented contract and error format; CI runs the full suite plus a backtest regression on every commit; and a load test sustains 5,000 symbols and 10,000 WebSocket clients.

**Only then** does Tier 3 become worth starting.

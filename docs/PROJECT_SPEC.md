# AlphaDesk — Multi-Agent Real-Time NSE Intelligence Platform
### Requirements + HLD + LLD (v1.1)

| | |
|---|---|
| **Doc owner** | yogender.godara@xecurify.com |
| **Date** | 2026-09-01 |
| **Market** | NSE (India) — Nifty 500 universe, `Asia/Kolkata`, INR |
| **Mode** | **Advisory only** — analyse, rank, track and notify. No order placement. |
| **Status** | Scope confirmed (D1–D3); ready to start P0 |

---

## 0. Scope Decisions

| # | Decision | Status | Consequence |
|---|---|---|---|
| D1 | Market = **NSE (India)** only. Universe = Nifty 500. All timestamps `Asia/Kolkata`. Currency INR. Adapters stay pluggable, but no second market is built in v1. | **CONFIRMED** | NSE session rules, holiday calendar, circuit bands and surveillance lists are first-class in the domain model (§0.1). |
| D2 | **Advisory only.** The system analyses, ranks, scores and *notifies*. It never places, modifies or cancels an order. No broker order API is wired, even read-write. | **CONFIRMED** | Broker credentials are requested with **read-only** scope. No OMS, no execution risk, materially smaller regulatory surface. |
| D3 | **Notifications are a core deliverable**, not an afterthought — multi-channel, prioritised, deduped, delivery-tracked. | **CONFIRMED** | Adds the Notification Service (§2.9, §5.10) and a delivery-latency NFR. |
| D4 | Not a SEBI-registered Research Analyst / Investment Adviser. Every screen and every notification carries an educational-use disclaimer. | Assumed | Legal review before any public or paid launch. |
| D5 | Real time = **streaming quotes on a 1s–5s cadence**, not tick-by-tick HFT (no co-location, no order-book arbitrage). | Assumed | HFT would need a completely different (C++/FPGA) stack. |
| D6 | Data vendors: Kite Connect / Upstox / Dhan (live + historical, read-only), NSE bhavcopy for EOD truth, a fundamentals feed, NSE corporate announcements + RSS for news. | Assumed | Cost and rate limits change the caching strategy, not the design. |

### 0.1 NSE-specific rules baked into the system

| Area | Rule |
|---|---|
| Session | Pre-open 09:00–09:15, continuous 09:15–15:30 IST, closing session 15:40–16:00. Agent cycles are session-aware; nothing "live" streams outside it. |
| Calendar | NSE trading-holiday calendar loaded yearly; special/muhurat sessions supported. No candle is fabricated for a non-trading day. |
| Circuit limits | Per-scrip price bands (2/5/10/20%). Upper/lower circuit → **hard veto** (you cannot get filled at a circuit price). |
| Surveillance | Stocks under **ASM / GSM** or in the **F&O ban list** → hard veto with the reason shown, never a silent drop. |
| Corporate actions | Bonus, split, rights and dividends adjust the historical candle series; unadjusted data is a top source of false technical signals. |
| Liquidity | Minimum 20-day average delivery-adjusted turnover; impact-cost check before any position size is suggested. |
| Settlement | T+1 — reflected in "when can I actually exit" guidance on every position. |
| India-specific signals | Delivery %, bulk/block deals, promoter pledge, FII/DII daily flows, India VIX. |

---

## 1. Product Summary

A real-time market intelligence desk staffed by an AI research team: **five specialist analyst agents** working the live market, **one deep research agent** investigating companies in the background, and a **Chief Decision Agent** that weighs them all and signs off on one accountable recommendation set.

| Role | Agent | Speed |
|---|---|---|
| Analysts | Technical · Fundamental · News & Sentiment · Macro & Sector · Risk | fast lane, parallel, < 8s |
| Researcher | Research Agent — filings, concall transcripts, moat, bull/bear case, cited dossier | slow lane, async, 30–120s |
| Decision maker | Chief Decision Agent (+ Critic pass) | judges, does not fetch |

The system answers four questions, continuously:

1. **Where do I invest?** → A ranked **Top 10** with entry, stop-loss, target and conviction score.
2. **Why?** → Chart evidence, fundamentals, news, macro/sector context, per-agent reasoning.
3. **How much risk?** → Position size, portfolio VaR, drawdown, correlation and concentration checks.
4. **What about what I already hold?** → Live scoring of every open position with a verdict: **ADD / HOLD / TRIM / EXIT**, and the trigger that caused the change.
5. **When do I need to look?** → Multi-channel **notifications** (in-app, web push, email, Telegram) the moment a stop is breached, a target is hit, a thesis breaks or a new pick appears — so the user does not have to sit watching the screen.

All tool access (market data, fundamentals, news, indicators, risk math, database) is exposed through **MCP servers**, so agents, backend and the React UI consume one governed tool surface.

**Advisory only.** The platform is a research and monitoring desk for **NSE equities**. It never places an order; broker access is read-only.

---

## 2. Functional Requirements

### 2.1 Data Ingestion (FR-1xx)

| ID | Requirement | Pri |
|---|---|---|
| FR-101 | Stream live quotes (LTP, bid/ask, volume) for the full Nifty 500 universe over broker WebSocket, with auto-reconnect and gap backfill. | P0 |
| FR-102 | Ingest and store OHLCV candles at 1m, 5m, 15m, 1h, 1d; build higher timeframes by rollup, never by re-fetch. | P0 |
| FR-103 | Ingest fundamentals: quarterly/annual financials, ratios, shareholding, earnings dates, corporate actions. Refresh daily + on earnings events. | P0 |
| FR-104 | Ingest news, exchange filings and announcements; deduplicate near-identical stories; map each item to affected tickers. | P0 |
| FR-105 | Ingest macro/flow data: index levels, India VIX, sector indices, FII/DII flows, USD-INR, crude, US 10Y. | P1 |
| FR-106 | Every stored record carries `source`, `ingested_at`, `as_of` for auditability and point-in-time correctness. | P0 |
| FR-107 | Load and honour the **NSE trading calendar and session windows**; reconcile the day's candles against the EOD bhavcopy and correct any drift. | P0 |
| FR-108 | Apply **corporate-action adjustments** (bonus, split, rights, dividend) to historical series; store both adjusted and raw prices. | P0 |
| FR-109 | Track per-scrip **circuit bands, ASM/GSM status and F&O ban list** daily; expose them as veto inputs. | P0 |
| FR-110 | Ingest India-specific signals: delivery %, bulk/block deals, promoter pledge, FII/DII flows, India VIX. | P1 |

### 2.2 Screening Funnel (FR-2xx)

Four stages, each one narrower and more expensive than the last. **The LLM is the last and smallest stage, never the first.**

| ID | Stage | Method | In → Out | Budget |
|---|---|---|---|---|
| FR-201 | **1. Rule screen** | deterministic filters: liquidity, impact cost, turnover, volatility floor, trend, momentum, relative strength, volume surge, surveillance exclusions | 500 → ~50 | < 2 s |
| FR-202 | **2. Algorithmic ranking** | factor composite + **ML ranker** predicting P(target before stop), calibrated (§6) — **no LLM** | 50 → ~15 | **< 50 ms** |
| FR-203 | **3. Agent analysis** | the 5 analyst agents, each fed a compact **Evidence Pack** (§7), never raw data | 15 → 15 scorecards | < 3 s |
| FR-204 | **4. Decision** | Chief Agent fuses, applies vetoes, ranks, emits Top 10 with rationale | 15 → 10 | < 1 s |
| FR-205 | Screen and ranking parameters (universe, min turnover, risk appetite, horizon: intraday / swing / positional) are user-configurable presets. | | | P1 |
| FR-206 | **Algo-only fallback mode:** if the LLM layer is unavailable or over budget, Stages 1–2 still publish a ranked list with entries, stops and targets — marked "algorithmic, unreviewed". The product degrades, it does not stop. | | | P0 |

### 2.3 Agents (FR-3xx)

The system runs **8 agent roles**: **5 fast analysts** (live cycle), **1 deep research agent** (slow lane, async), **1 Chief Decision Agent** that judges, and **1 Critic** that adversarially challenges the leading picks. Every agent has a single well-defined job, a fixed output schema, and its **own scoped set of MCP tools** — no agent can reach data outside its mandate (§5.3.1).

#### The 5 analyst agents — live cycle, run in parallel, 8s budget

| ID | Agent | Job | MCP servers it may call | Output |
|---|---|---|---|---|
| FR-301 | **Technical Analyst** | Trend/regime, RSI, MACD, EMA stack, ADX, ATR, Bollinger, VWAP, volume profile, S/R levels, pattern detection (breakout, flag, double-top, H&S), multi-timeframe agreement. | `technical`, `market-data` | score, trend, entry zone, invalidation level, patterns[] |
| FR-302 | **Fundamental Analyst** | Valuation vs sector (P/E, PEG, P/B, EV/EBITDA), growth, margins, ROE/ROCE, leverage, earnings-surprise history, quality flags. Reads the Research Agent's dossier as context. | `fundamentals`, `research` (read dossier) | score, valuation verdict, growth verdict, red_flags[] |
| FR-303 | **News & Sentiment Analyst** | Time-decayed sentiment from news/filings/social, event detection (earnings, order wins, downgrades, litigation, promoter pledge), materiality rating. | `news`, `market-data` | score, sentiment, events[], event_risk |
| FR-304 | **Macro & Sector Analyst** | Index regime (risk-on/off), sector rotation and relative strength, market breadth, FII/DII flows, global drivers. | `market-data`, `news`, `fundamentals` (sector aggregates) | score, regime, sector_rank, tailwind/headwind |
| FR-305 | **Risk Analyst** | Realised/implied vol, beta, ATR stop, max drawdown, VaR/CVaR contribution, correlation with existing holdings, liquidity/impact cost, sector concentration, position size. | `risk`, `portfolio`, `market-data` | risk_score, stop_loss, target, max_qty, warnings[] |

#### The research agent — slow lane, asynchronous

| ID | Agent | Job | MCP servers | Output |
|---|---|---|---|---|
| FR-306 | **Research Agent** | Deep, multi-step, open-ended investigation of one company: annual report and quarterly filings, **earnings-call transcripts and management commentary/guidance**, business model, revenue mix, moat, customer/supplier concentration, capex and order book, competitive position vs peers, industry and regulatory backdrop, governance and related-party red flags, bull vs bear case. Produces a **research dossier** with every claim cited to a source URL/document. | `research` (web search + fetch + document parse), `fundamentals`, `news`, `market-data` | dossier: thesis, bull_case[], bear_case[], moat rating, guidance, red_flags[], citations[], quality score |

#### The decision agent

| ID | Agent | Job | Output |
|---|---|---|---|
| FR-307 | **Chief Decision Agent** | Fuses the 5 analyst scorecards using **accuracy-weighted** aggregation, reads the research dossier for qualitative context, resolves disagreement, applies hard risk vetoes, ranks, and produces the final call + calibrated confidence. **Judges only — it fetches no market data and raises no alerts.** Notifications are owned end to end by the deterministic trigger engine. | `risk` + `portfolio` (constraint checks), `research` (dossier read), `memory` (read). No `algo`, no `market-data`, no `notify`. → Top-10 list, conviction, action, reasoning, confidence |

#### Rules that apply to every agent

| ID | Requirement | Pri |
|---|---|---|
| FR-308 | Each agent returns **schema-validated JSON**. A response failing validation is retried once, then that agent is marked `degraded` and excluded with its weight redistributed. | P0 |
| FR-309 | All numeric values (indicators, ratios, VaR, sizing) are computed **in deterministic code** and passed to the LLM. Agents reason over numbers; they never invent them. | P0 |
| FR-310 | Agents access data **only through their permitted MCP tools** — no direct vendor SDK calls, no reaching into another agent's domain. Enforced at the MCP client layer (§5.3.1). | P0 |
| FR-311 | The 5 analysts run **in parallel**; the Chief Agent starts as soon as a quorum (≥4 of 5) responds or the 8s budget expires. | P0 |
| FR-312 | A **Critic pass** adversarially challenges the top-3 picks ("what would make this wrong?") before publishing. | P1 |
| FR-313 | Every agent may **abstain** when evidence is insufficient; abstention removes its weight rather than adding noise. | P0 |

#### 2.3.1 Research Agent — cadence and guarantees

The Research Agent is deliberately **outside the 8s live cycle**. Deep research is multi-step and takes 30–120s; forcing it into the fast path would either blow the latency budget or produce shallow work. Instead it runs on its own schedule and its output is a cached artefact the fast agents read.

| ID | Requirement | Pri |
|---|---|---|
| FR-314 | Dossiers are generated **asynchronously** and cached per symbol with a freshness TTL (default 30 days). Analysts read the cached dossier; they never block on research. | P0 |
| FR-315 | A dossier is **regenerated on trigger**: quarterly results, a materiality-5 news event, a guidance change, a rating action, or entry into the Top-10 / user's portfolio. | P0 |
| FR-316 | **On-demand deep research** from the UI ("Research this stock") with live progress streamed over WebSocket. | P0 |
| FR-317 | Every claim in a dossier carries a **citation** (source name, URL/document, publication date). An uncited claim is stripped before storage — this is the guardrail that keeps open-ended web research from becoming a hallucination surface. | P0 |
| FR-318 | Source allow-list and trust tiering: exchange filings and company documents rank above mainstream financial media, which ranks above blogs/forums. Tier is stored per citation and shown in the UI. | P0 |
| FR-319 | Each dossier gets a **quality score** (coverage, citation density, source tier, recency). A low-quality dossier is marked as such and given reduced weight by the Chief Agent. | P1 |
| FR-320 | Dossiers are **versioned and diffed** — "what changed since last quarter" is a first-class view, and a material change is itself a notification trigger. | P1 |
| FR-321 | Research runs are budget-capped (max tool calls, max tokens, max wall-clock per dossier) to bound cost. | P0 |

### 2.4 Recommendations & Charts (FR-4xx)

| ID | Requirement | Pri |
|---|---|---|
| FR-401 | Publish a ranked Top 10 with conviction (0–100), action (BUY / ACCUMULATE / WATCH), entry zone, stop-loss, T1/T2 targets, risk-reward, horizon, position size, and per-agent contribution breakdown. | P0 |
| FR-402 | Interactive chart per stock: candlesticks, volume, overlays (EMA/BB/VWAP), sub-panes (RSI/MACD), and **annotated markers** for detected patterns, entry, SL and targets. | P0 |
| FR-403 | Explicit **exit guidance**: for each pick, the chart-based conditions that invalidate the thesis (close below level X, RSI divergence, volume dry-up, event risk). | P0 |
| FR-404 | Every recommendation is immutably logged with its full input snapshot for later accuracy scoring. | P0 |
| FR-405 | Show disagreement transparently — where agents conflict, surface it instead of hiding it in an average. | P1 |

### 2.5 Portfolio & Live Position Tracking (FR-5xx)

| ID | Requirement | Pri |
|---|---|---|
| FR-501 | User records a holding (ticker, qty, avg price, date) manually or via broker/CSV import. | P0 |
| FR-502 | Live P&L per position and portfolio-wide, updated from the streaming feed (≤1s UI lag). | P0 |
| FR-503 | Continuous **health score (0–100)** per position with a verdict **ADD / HOLD / TRIM / EXIT**, plus the reason for any change since the last evaluation. | P0 |
| FR-504 | Thesis-invalidation alerts: stop-loss breach, trailing-stop hit, target reached, adverse event, technical breakdown, sector regime flip. | P0 |
| FR-505 | Portfolio risk panel: total exposure, VaR/CVaR (95%), beta, max drawdown, sector/stock concentration, correlation heatmap, cash buffer. | P0 |
| FR-506 | Rebalance suggestion: what to trim, what to add, sized against the risk budget. | P1 |
| FR-507 | Watchlists with the same live scoring, minus P&L. | P1 |
| FR-508 | **Paper portfolio**: auto-track every published Top-10 pick as a simulated position with full transaction costs (STAT-1), producing an honest live track record independent of what the user actually traded. | P0 |
| FR-509 | Corporate actions adjust open positions automatically (DI-3), with an informational notification — never a false stop-loss alert. | P0 |
| FR-510 | Per-user LLM cost budget with a soft cap (degrade to algo-only) and a hard cap. | P1 |

### 2.6 Accuracy & Learning (FR-6xx)

| ID | Requirement | Pri |
|---|---|---|
| FR-601 | Outcome tracking: every recommendation is auto-evaluated at +1d, +1w, +1m against its entry/SL/target. | P0 |
| FR-602 | Rolling per-agent accuracy: hit-rate, Brier score, calibration curve — sliced by market regime and sector. | P0 |
| FR-603 | Chief Agent weights are derived from rolling agent accuracy (recomputed nightly), not hard-coded. | P0 |
| FR-604 | Backtest harness: replay any date range through the same pipeline using point-in-time data (no look-ahead). | P1 |
| FR-605 | Accuracy dashboard: win rate, avg R multiple, equity curve of recommendations vs Nifty benchmark. | P1 |

### 2.7 MCP Layer (FR-7xx)

| ID | Requirement | Pri |
|---|---|---|
| FR-701 | Expose all capabilities as MCP servers: `market-data`, `fundamentals`, `news`, `technical`, `risk`, `portfolio`, `backtest`. | P0 |
| FR-702 | Agents access data **only** through MCP tools — no direct vendor SDK calls from agent code. | P0 |
| FR-703 | Every MCP tool call is traced: tool, args, latency, cache hit/miss, cost, result hash. | P0 |
| FR-704 | React **MCP Console**: live server health, tool catalogue, invocation trace timeline, latency histogram, error rate, manual tool invocation for debugging. | P1 |
| FR-705 | Per-tool rate limiting, timeout and circuit breaker; a dead vendor degrades one agent, never the platform. | P0 |

### 2.8 React Frontend (FR-8xx)

| ID | Screen | Contents |
|---|---|---|
| FR-801 | **Dashboard** | Market regime banner, index/breadth strip, Top-10 preview, portfolio summary, live alert feed. |
| FR-802 | **Top 10 Picks** | Ranked cards → conviction bar, agent-score radar, entry/SL/target, R:R, sparkline; filter by horizon/sector/risk. |
| FR-803 | **Stock Detail** | Full annotated chart, 5 analyst panels with reasoning, event timeline, peer comparison, "why this rank". |
| FR-803b | **Research tab** (inside Stock Detail) | The dossier: thesis, bull vs bear case side by side, moat rating, management guidance, red flags — **every claim with a clickable citation and source-tier badge**. "Research this stock" button with live progress; version history with a "what changed since last quarter" diff. |
| FR-804 | **Portfolio** | Positions table with live P&L, health score, verdict chip, trigger reason, allocation donut, equity curve. |
| FR-805 | **Risk Center** | VaR/CVaR, correlation heatmap, concentration bars, stress scenarios (−5% index, sector shock, vol spike). |
| FR-806 | **Agent & MCP Console** | Agent status, latency, token/cost, per-agent accuracy history, MCP traces. |
| FR-807 | **Accuracy / Backtest** | Historical performance, calibration plots, replay runner. |
| FR-808 | *(cross-cutting)* | All live values arrive over **WebSocket** — no polling for prices. UI stays responsive with 500 streaming symbols. |
| FR-809 | **Notification Center** | Inbox of all alerts with severity colouring, filters, read/unread, snooze, mute-per-symbol, and a channel-preference settings panel. |

### 2.9 Notifications & Alerting (FR-9xx)

The alert *engine* sits on the hot path (deterministic, no LLM), so a stop-loss breach fires in under a second. The LLM only writes the human explanation afterwards and attaches it to the already-delivered alert.

**Trigger catalogue**

| ID | Trigger | Severity | Default channels |
|---|---|---|---|
| FR-901 | Stop-loss breached / trailing stop hit on an open position | CRITICAL | push + in-app + Telegram (+ SMS opt-in) |
| FR-902 | Target T1 / T2 reached | HIGH | push + in-app |
| FR-903 | Position verdict changes (HOLD→TRIM, HOLD→EXIT, etc.) | HIGH | push + in-app |
| FR-904 | Thesis invalidated (agent drivers no longer true) | HIGH | push + in-app + email digest |
| FR-905 | New Top-10 published / a pick enters or leaves the list | MEDIUM | in-app + optional push |
| FR-906 | Entry zone touched on a watchlist pick | HIGH | push + in-app |
| FR-907 | Material news or corporate event on a held symbol (materiality ≥ 4) | HIGH | push + in-app |
| FR-908 | Portfolio risk breach: VaR, sector concentration or drawdown over limit | CRITICAL | push + in-app + email |
| FR-909 | Market regime flip (risk-on ↔ risk-off), India VIX spike | MEDIUM | in-app + daily digest |
| FR-910 | Scrip enters ASM/GSM, F&O ban, or hits a circuit | HIGH | push + in-app |
| FR-911 | Scheduled digests: pre-open brief (08:45), mid-session pulse (12:30), post-close wrap (16:15) | LOW | email + in-app (+ Telegram opt-in) |
| FR-912 | System degradation (vendor down, stale data, agent degraded) | MEDIUM | in-app + admin email |

**Delivery requirements**

| ID | Requirement | Pri |
|---|---|---|
| FR-920 | Channels: **in-app (WebSocket)**, **Web Push**, **email**, **Telegram bot**; mobile FCM/APNs and SMS behind the same interface for later. | P0 |
| FR-921 | Per-user, per-trigger, per-channel preference matrix with a severity floor (e.g. "push me only for HIGH and above"). | P0 |
| FR-922 | **Deduplication**: identical (user, symbol, trigger) suppressed within a cooldown window (default 15 min); repeated escalation only on a worsening state. | P0 |
| FR-923 | **Rate limiting**: max N notifications per user per hour, with CRITICAL always exempt; surplus collapses into one grouped digest. | P0 |
| FR-924 | **Quiet hours**: nothing outside the NSE session except CRITICAL and scheduled digests; user-configurable. | P0 |
| FR-925 | **Delivery tracking**: every notification row records queued → sent → delivered → read, plus failures and retries (3 attempts, exponential backoff, dead-letter queue). | P0 |
| FR-926 | Every alert carries context — symbol, trigger, price, level breached, suggested action, and a deep link to the exact screen. | P0 |
| FR-927 | Alerts are **idempotent**: a trigger firing on repeated ticks produces exactly one notification per state transition, not one per tick. | P0 |
| FR-928 | Every outbound notification carries the "educational, not investment advice" disclaimer footer. | P0 |
| FR-929 | User-defined custom alerts: price above/below, % move, indicator cross, volume spike. | P1 |
| FR-930 | Alert efficacy tracking: which alert types the user acts on, so noisy triggers can be tuned down. | P2 |

---

## 3. Non-Functional Requirements

### 3.1 Performance & Latency Budget

| ID | Path | Target (p95) |
|---|---|---|
| NFR-101 | Tick ingest → Redis → WS push to UI | **< 150 ms** |
| NFR-102 | Indicator recompute on new candle (per symbol) | < 20 ms |
| NFR-103 | Stage-1 rule screen over 500 symbols | < 2 s |
| NFR-103b | Stage-2 algorithmic ranking (factor + ML) over 50 candidates | **< 50 ms** |
| NFR-103c | Evidence Pack construction per symbol per agent | < 30 ms |
| NFR-104 | Single analyst agent on an Evidence Pack (~1.5 KB input) | < 3 s |
| NFR-105 | Full cycle: screen → algo rank → 5 analysts on 15 → Chief decision | **< 5 s** |
| NFR-105a | Algo-only fallback cycle (LLM layer down, FR-206) | < 2.5 s |
| NFR-105b | Research Agent full dossier (slow lane, never blocking) | < 120 s |
| NFR-105c | Cached dossier read by an analyst | < 50 ms |
| NFR-106 | REST read API (portfolio, picks) | < 200 ms |
| NFR-107 | Position health re-score on price event | < 500 ms |
| NFR-108 | Trigger fires → in-app / push notification delivered | **< 1 s** |
| NFR-109 | Trigger fires → Telegram / email delivered | < 5 s |
| NFR-110 | Chart initial render (1y daily candles) | < 800 ms |
| NFR-111 | Notification fan-out throughput | 10,000 notifications/min sustained |

### 3.2 Scalability
- **NFR-201** — 5,000 symbols and 10,000 concurrent WS clients on horizontally scaled gateways.
- **NFR-202** — Stateless services behind a load balancer; only Redis/DB hold state.
- **NFR-203** — Fan-out via Redis Streams (v1) with a Kafka-compatible interface for the scale path.
- **NFR-204** — LLM cost bounded by design: LLM runs on ~50 candidates, not 500; results cached per (symbol, candle-close, agent version).
- **NFR-205** — Agent workers autoscale on queue depth.

### 3.3 Reliability
- **NFR-301** — 99.5% uptime during market hours; degraded mode (stale-data banner) instead of blank screens.
- **NFR-302** — Circuit breaker + exponential backoff per vendor; last-good-value cache with explicit staleness age.
- **NFR-303** — WebSocket auto-reconnect with sequence-gap backfill.
- **NFR-304** — Idempotent writes; recommendation generation is retry-safe.
- **NFR-305** — Notifications are **at-least-once with idempotency keys**: a CRITICAL alert is never silently lost, and a duplicate is never shown twice. Channel failures retry 3× with backoff, then land in a dead-letter queue with an admin alarm.
- **NFR-306** — A dead notification channel (Telegram/SMTP down) never blocks the others; delivery is per-channel and independent.

### 3.4 Accuracy & Trust
- **NFR-401** — Zero hallucinated numbers: every figure shown traces to a stored record (`source`, `as_of`).
- **NFR-402** — Confidence must be calibrated — measured, not asserted.
- **NFR-403** — Full explainability: any recommendation can be replayed to its exact inputs.
- **NFR-404** — Point-in-time data integrity in backtests (no survivorship or look-ahead bias).

### 3.5 Security & Compliance
- **NFR-501** — JWT auth + refresh, RBAC (viewer / trader / admin).
- **NFR-502** — Broker tokens and API keys encrypted at rest (AES-256 / KMS); never returned to the client.
- **NFR-503** — TLS everywhere; rate limiting and audit log on all mutating endpoints.
- **NFR-504** — Prominent "educational, not investment advice" disclaimer on every screen **and every outbound notification**; SEBI-compliance review before public release.
- **NFR-505** — PII isolated from market data; user data export/delete supported. Notification history is user data and is deleted with the account.
- **NFR-506** — **Broker integration is read-only by policy and by scope.** No order-placement endpoint exists in the codebase; this is enforced by an architectural test in CI, not by convention.
- **NFR-507** — Notification channel identifiers (email, Telegram chat ID, push tokens) are verified via double opt-in and revocable in one click.

### 3.6 Observability & Ops
- **NFR-601** — OpenTelemetry traces spanning UI → API → agent → MCP → vendor.
- **NFR-602** — Prometheus + Grafana: latency, queue depth, cache hit rate, agent accuracy, token spend, **validator rejection rate (the hallucination metric)**, memory hit rate, ML ranker AUC drift.
- **NFR-603** — Structured JSON logs with correlation IDs; every LLM call logged (prompt hash, tokens, cost, latency).
- **NFR-604** — Dockerised, one-command local bring-up; CI with lint, tests and a backtest smoke run.

---

## 4. High-Level Design (HLD)

### 4.1 Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│  REACT FRONTEND (Vite + TS)                                              │
│  Dashboard │ Top 10 │ Stock Detail │ Portfolio │ Risk │ MCP Console      │
│  TanStack Query (REST)  ·  WebSocket client (live)  ·  Lightweight Charts│
└───────────────┬──────────────────────────────┬───────────────────────────┘
                │ REST/JSON                    │ WSS (prices, alerts, picks)
┌───────────────▼──────────────────────────────▼───────────────────────────┐
│  API GATEWAY  (FastAPI)    auth · rate limit · REST · WS hub             │
└───────┬──────────────────────┬───────────────────────┬───────────────────┘
        │                      │                       │
┌───────▼───────┐ ┌───────▼──────────┐ ┌──────▼──────────┐ ┌────▼─────────────┐
│ HOT PATH      │ │ ORCHESTRATOR     │ │ PORTFOLIO /     │ │ NOTIFICATION     │
│ (no LLM)      │ │ (asyncio, 5.11.1)│ │ TRACKING SVC    │ │ SERVICE (no LLM) │
│ ingest → norm │ │ fan-out 5 agents │ │ live P&L,       │ │ trigger eval →   │
│ → indicators  │ │ quorum · critic  │ │ health score,   │ │ dedup · throttle │
│ → screen      │ │ → fuse → Top 10  │ │ verdict, risk   │ │ · quiet hours    │
│ → cache       │ │                  │ │                 │ │ → channel fanout │
└───────┬───────┘ └───────┬──────────┘ └──────┬──────────┘ └────┬─────────────┘
        │                 │                   │                 │
        │                 │            events │                 ├─► in-app (WS)
        │                 │                   │                 ├─► Web Push
        │       ┌─────────▼───────────────────▼────────┐        ├─► Email (SES)
        │       │ FAST LANE — ANALYST POOL (parallel)  │        └─► Telegram bot
        │       │ Technical · Fundamental · News       │           (FCM/APNs, SMS
        │       │ Macro/Sector · Risk    [8s budget]   │            behind same API)
        │       │              ↓ scorecards            │
        │       │   CHIEF DECISION AGENT  →  CRITIC    │
        │       └───┬──────────────────────────┬───────┘
        │           │ reads cached dossier     │
        │       ┌───▼──────────────────────┐   │
        │       │ SLOW LANE — RESEARCH     │   │  async · 30–120s
        │       │ AGENT (deep, multi-step) │   │  filings · concalls ·
        │       │ → cited dossier, cached  │   │  moat · bull/bear case
        │       └───┬──────────────────────┘   │
        │           │  MCP protocol (stdio / HTTP)
        │       ┌───▼──────────────────────────▼───────┐
        │       │  MCP SERVER LAYER (per-agent scoped) │
        │       │ market-data│fundamentals│news│risk   │
        │       │ technical│portfolio│research│notify  │
        │       │ backtest                             │
        │       └─────────┬────────────────────────────┘
        │                 │
┌───────▼─────────▼────────────────────────────────────────────────────────┐
│ DATA LAYER                                                               │
│ Redis (hot quotes, pub/sub, cache, locks, notification queue)            │
│ TimescaleDB (ticks, OHLCV, indicators) │ PostgreSQL (users, portfolio,   │
│ recos, agent runs, accuracy, notifications) │ pgvector (news embeddings) │
│ S3/MinIO (snapshots, backtest artifacts)                                 │
└───────┬──────────────────────────────────────────────────────────────────┘
        │  vendor adapters (pluggable)
   Broker WS/REST **read-only** (Kite/Upstox/Dhan) · NSE bhavcopy & calendar ·
   Fundamentals API · NSE announcements + news/RSS · Macro & FII/DII feeds
```

### 4.2 The three-lane principle (this is what makes it fast *and* deep)

| | **Hot lane** | **Fast lane** | **Slow lane** |
|---|---|---|---|
| Work | quotes, indicators, patterns, screening, **factor + ML ranking**, P&L, health verdicts, alert triggers, Evidence Pack build | 5 analyst agents + Chief decision + critic | Research Agent — filings, concalls, moat, bull/bear case |
| Tech | vectorised numeric code + LightGBM + Redis, **no LLM** | Sonnet 5 agents over MCP, parallel, ~1.5 KB input each | Opus 5 with extended thinking + web research tools |
| Latency | 20–150 ms | 3–5 s | 30–120 s |
| Trigger | every tick / candle close | candle close, event, user request | results, material event, Top-10 entry, on demand |
| Scale | all 500+ symbols | **~15 candidates** | 1 company per run, cached 30 days |
| Output consumed by | UI directly | UI + notifications | cached dossier read by Fundamental + Chief agents |

Three lanes, one rule: **nothing the user watches ever waits on a slower lane.** Prices and stop-loss alerts never wait on an LLM; the analyst cycle never waits on deep research. Research results arrive as a cached artefact the fast lane reads for free.

This is also the cost answer — deep research is the most expensive operation in the system, so it runs once per company per quarter (or on a real trigger), not once per analysis cycle.

### 4.3 Decision flow

```
market event / schedule
   → Stage 1  rule screen                    500 → 50    [< 2 s, no LLM]
   → Stage 2  factor composite + ML ranker    50 → 15    [< 50 ms, no LLM]
   → build Evidence Pack per (symbol, agent): facts + memories, ~1.5 KB
   → load cached research dossiers (stale/missing → queue async research,
     proceed without blocking; dossier weight = 0 until it lands)
   → parallel fan-out: TA · FA · News · Macro · Risk   [3s budget, quorum 4/5]
   → output validator: every claim must cite a fact/memory ID, every number
     must match the fact table → else retry once, then abstain
   → normalise scorecards (0–100 + confidence + evidence)
   → accuracy-weighted fusion  ──►  hard risk vetoes  ──►  rank
   → Critic pass on top 3 (challenge the thesis)
   → publish Top 10 → persist snapshot → WS push → schedule outcome scoring
```

### 4.4 Conflict resolution (accuracy comes from disagreement, not consensus)

1. Normalise every agent to a 0–100 score with a self-reported confidence.
2. Weight `w_i` = rolling regime-specific accuracy of agent *i* × its confidence.
3. Fuse: `conviction = Σ(w_i · score_i) / Σ w_i`.
4. **Hard vetoes** (override any score): liquidity below floor, promoter-pledge/fraud flag, position size 0 from the Risk Agent, earnings inside the horizon with unsized event risk.
5. **Dispersion penalty**: high variance across agents cuts conviction and is surfaced as "agents disagree".
6. Critic pass may demote, never promote.

---

## 5. Low-Level Design (LLD)

### 5.1 Tech stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | React 18 + TypeScript + Vite, TailwindCSS, shadcn/ui | fast build, typed contracts |
| Charts | TradingView **Lightweight Charts** (+ Recharts for analytics) | ~45 KB, 60 fps under streaming updates |
| State | Zustand (client) + TanStack Query (server) + native WS | minimal re-render churn |
| API | Python **FastAPI** (async) + Pydantic v2 | async I/O, schema validation for free |
| Fast-lane orchestration | **Plain `asyncio` + a typed state machine (~300 LOC)** — not LangGraph. See §5.11.1 | the live cycle is a 3-node DAG under a 5s budget; a framework adds latency, an upgrade treadmill and opaque stack traces for control flow we can write exactly |
| Slow-lane orchestration | **LangGraph** for the Research Agent only | genuine multi-step loops, checkpointing and resumability across a 30–120s run — where a graph framework actually earns its cost |
| Agents | Claude Sonnet 5 for the 5 analysts; Claude Opus 5 for the Research Agent and the Chief Agent; Haiku 4.5 as degraded fallback | latency/cost matched to the job |
| Research tools | Web search + document fetch/parse (PDF annual reports, concall transcripts) behind the `research` MCP server | keeps open-ended research governed, traced and cacheable |
| MCP | Official Python MCP SDK, one server per domain | governed, reusable tool surface |
| Numerics | pandas / numpy / pandas-ta, vectorised and precomputed | deterministic, testable |
| ML | **LightGBM** ranker + scikit-learn (isotonic calibration), MLflow for model registry / champion-challenger | fast CPU inference (< 50ms), interpretable feature importance, no GPU needed |
| Cache/Bus | Redis 7 (Streams + pub/sub + TTL cache) | one dependency, sub-ms |
| Time series | TimescaleDB (Postgres extension) | hypertables, continuous aggregates for rollups |
| RDBMS | PostgreSQL 16 + pgvector | portfolio, recos, audit, news RAG |
| Infra | Docker Compose → Kubernetes; OTel + Prometheus + Grafana | local parity, clear scale path |

**Model routing:** the 5 analysts run on Sonnet 5 (cheap, parallel, structured output); the Chief Decision Agent + Critic run on Opus 5 (judgement, conflict resolution); the Research Agent runs on Opus 5 with extended thinking and a hard tool/token/wall-clock budget (FR-321). Prompt caching on the static instruction block; most tool results are served from cache within a candle window. Deep research is the cost centre — it is cached 30 days and trigger-driven, so it is amortised across many analysis cycles.

### 5.2 Database schema (core tables)

```sql
-- ---------- market data (TimescaleDB hypertables) ----------
CREATE TABLE candles (
  symbol      TEXT NOT NULL,
  tf          TEXT NOT NULL,              -- 1m,5m,15m,1h,1d
  ts          TIMESTAMPTZ NOT NULL,
  open NUMERIC, high NUMERIC, low NUMERIC, close NUMERIC,
  volume BIGINT,
  PRIMARY KEY (symbol, tf, ts)
);
SELECT create_hypertable('candles','ts');

CREATE TABLE indicators (            -- precomputed, hot-path readable
  symbol TEXT, tf TEXT, ts TIMESTAMPTZ,
  rsi14 NUMERIC, macd NUMERIC, macd_sig NUMERIC,
  ema20 NUMERIC, ema50 NUMERIC, ema200 NUMERIC,
  atr14 NUMERIC, adx14 NUMERIC, bb_up NUMERIC, bb_lo NUMERIC,
  vwap NUMERIC, rel_strength NUMERIC,
  PRIMARY KEY (symbol, tf, ts)
);

CREATE TABLE fundamentals (
  symbol TEXT, period DATE, as_of TIMESTAMPTZ,
  pe NUMERIC, pb NUMERIC, peg NUMERIC, ev_ebitda NUMERIC,
  roe NUMERIC, roce NUMERIC, debt_equity NUMERIC,
  rev_growth_yoy NUMERIC, profit_growth_yoy NUMERIC,
  promoter_pledge NUMERIC, sector TEXT, mcap NUMERIC,
  PRIMARY KEY (symbol, period)
);

-- ---------- NSE reference data ----------
CREATE TABLE trading_calendar (
  trade_date DATE PRIMARY KEY, is_open BOOL,
  session_start TIMESTAMPTZ, session_end TIMESTAMPTZ, note TEXT  -- muhurat etc.
);

CREATE TABLE scrip_master (
  symbol TEXT PRIMARY KEY, isin TEXT, name TEXT, series TEXT,   -- EQ, BE...
  lot_size INT, tick_size NUMERIC, sector TEXT, index_membership TEXT[],
  circuit_band NUMERIC,          -- 2/5/10/20 %
  asm_stage TEXT, gsm_stage TEXT, fno_ban BOOL,
  avg_turnover_20d NUMERIC, impact_cost NUMERIC, updated_at TIMESTAMPTZ
);

CREATE TABLE corporate_actions (
  id UUID PRIMARY KEY, symbol TEXT, ex_date DATE,
  action_type TEXT,              -- bonus|split|rights|dividend
  ratio_num NUMERIC, ratio_den NUMERIC, amount NUMERIC,
  adjustment_factor NUMERIC, applied BOOL
);

CREATE TABLE news_items (
  id UUID PRIMARY KEY, symbol TEXT, published_at TIMESTAMPTZ,
  source TEXT, headline TEXT, url TEXT, body TEXT,
  sentiment NUMERIC,            -- -1..+1
  materiality SMALLINT,         -- 1..5
  event_type TEXT,              -- earnings|order_win|downgrade|litigation|...
  embedding VECTOR(1024),
  content_hash TEXT UNIQUE      -- dedup
);

-- ---------- agents & decisions ----------
CREATE TABLE analysis_runs (
  run_id UUID PRIMARY KEY, started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ,
  universe TEXT, horizon TEXT, candidate_count INT,
  market_regime TEXT, status TEXT, total_cost_usd NUMERIC
);

CREATE TABLE agent_outputs (
  id UUID PRIMARY KEY, run_id UUID REFERENCES analysis_runs, symbol TEXT,
  agent TEXT,                    -- technical|fundamental|news|macro|risk
  score NUMERIC, confidence NUMERIC,
  payload JSONB,                 -- full schema-validated verdict
  evidence JSONB,                -- {metric: {value, source, as_of}}
  latency_ms INT, tokens INT, model TEXT, agent_version TEXT
);

CREATE TABLE research_dossiers (
  id UUID PRIMARY KEY, symbol TEXT, version INT,
  generated_at TIMESTAMPTZ, expires_at TIMESTAMPTZ,
  trigger TEXT,                  -- scheduled|results|material_news|top10|on_demand
  business_model TEXT, revenue_mix JSONB, moat_rating SMALLINT,   -- 1..5
  management_guidance TEXT, capex_orderbook TEXT,
  customer_concentration TEXT, competitive_position TEXT,
  industry_outlook TEXT, regulatory_notes TEXT,
  bull_case JSONB, bear_case JSONB, red_flags JSONB,
  thesis TEXT, quality_score NUMERIC,        -- coverage · citations · tier · recency
  tool_calls INT, tokens INT, cost_usd NUMERIC, wall_clock_ms INT,
  UNIQUE (symbol, version)
);
CREATE INDEX ON research_dossiers (symbol, generated_at DESC);

CREATE TABLE dossier_citations (   -- every claim must trace to a source (FR-317)
  id UUID PRIMARY KEY, dossier_id UUID REFERENCES research_dossiers,
  claim_path TEXT,               -- e.g. bull_case[2]
  source_name TEXT, source_url TEXT, published_at DATE,
  source_tier SMALLINT,          -- 1=filing/company doc 2=financial media 3=other
  excerpt TEXT
);

CREATE TABLE recommendations (
  id UUID PRIMARY KEY, run_id UUID, symbol TEXT, rank INT,
  action TEXT,                   -- BUY|ACCUMULATE|WATCH|AVOID
  conviction NUMERIC, dispersion NUMERIC,
  entry_low NUMERIC, entry_high NUMERIC,
  stop_loss NUMERIC, target1 NUMERIC, target2 NUMERIC,
  risk_reward NUMERIC, horizon TEXT, suggested_qty INT,
  thesis TEXT, invalidation TEXT,
  agent_breakdown JSONB, created_at TIMESTAMPTZ
);

CREATE TABLE recommendation_outcomes (
  reco_id UUID REFERENCES recommendations, horizon_bucket TEXT,  -- 1d|1w|1m
  checked_at TIMESTAMPTZ, price NUMERIC, pct_return NUMERIC,
  r_multiple NUMERIC, hit_target BOOL, hit_stop BOOL, correct BOOL,
  PRIMARY KEY (reco_id, horizon_bucket)
);

CREATE TABLE agent_accuracy (      -- recomputed nightly, drives fusion weights
  agent TEXT, regime TEXT, sector TEXT, window_days INT,
  hit_rate NUMERIC, brier NUMERIC, avg_r NUMERIC,
  weight NUMERIC, updated_at TIMESTAMPTZ,
  PRIMARY KEY (agent, regime, sector, window_days)
);

-- ---------- users & portfolio ----------
CREATE TABLE users (id UUID PRIMARY KEY, email TEXT UNIQUE, role TEXT,
                    risk_profile TEXT, capital NUMERIC, created_at TIMESTAMPTZ);

CREATE TABLE positions (
  id UUID PRIMARY KEY, user_id UUID, symbol TEXT,
  qty NUMERIC, avg_price NUMERIC, opened_at TIMESTAMPTZ,
  stop_loss NUMERIC, target NUMERIC, trailing_stop NUMERIC,
  source_reco_id UUID NULL, status TEXT       -- open|closed
);

CREATE TABLE position_health (     -- time series of the live verdict
  position_id UUID, ts TIMESTAMPTZ,
  ltp NUMERIC, pnl_abs NUMERIC, pnl_pct NUMERIC,
  health_score NUMERIC,            -- 0..100
  verdict TEXT,                    -- ADD|HOLD|TRIM|EXIT
  reason TEXT, drivers JSONB,
  PRIMARY KEY (position_id, ts)
);

-- ---------- notifications ----------
CREATE TABLE notifications (
  id UUID PRIMARY KEY, user_id UUID, symbol TEXT,
  trigger_type TEXT,          -- stop_hit|target_hit|verdict_change|thesis_break|
                              -- new_picks|entry_zone|material_news|risk_breach|
                              -- regime_flip|surveillance|digest|system
  severity TEXT,              -- CRITICAL|HIGH|MEDIUM|LOW
  title TEXT, body TEXT,
  explanation TEXT,           -- LLM-written, attached asynchronously; may be NULL
  payload JSONB,              -- price, level_breached, suggested_action, reco_id
  deep_link TEXT,
  dedup_key TEXT NOT NULL,    -- hash(user, symbol, trigger, state_bucket)
  state_hash TEXT,            -- fires only on state transition, not per tick
  created_at TIMESTAMPTZ, read_at TIMESTAMPTZ, snoozed_until TIMESTAMPTZ
);
CREATE UNIQUE INDEX ON notifications (dedup_key, date_trunc('hour', created_at));
CREATE INDEX ON notifications (user_id, created_at DESC) WHERE read_at IS NULL;

CREATE TABLE notification_deliveries (
  id UUID PRIMARY KEY, notification_id UUID REFERENCES notifications,
  channel TEXT,               -- in_app|web_push|email|telegram|fcm|sms
  status TEXT,                -- queued|sent|delivered|failed|suppressed
  suppressed_reason TEXT,     -- quiet_hours|rate_limit|dedup|user_pref|unverified
  attempts INT DEFAULT 0, last_error TEXT,
  queued_at TIMESTAMPTZ, sent_at TIMESTAMPTZ, delivered_at TIMESTAMPTZ
);

CREATE TABLE notification_prefs (
  user_id UUID, trigger_type TEXT, channel TEXT,
  enabled BOOL, min_severity TEXT,
  quiet_hours_start TIME, quiet_hours_end TIME, timezone TEXT DEFAULT 'Asia/Kolkata',
  max_per_hour INT DEFAULT 20,
  PRIMARY KEY (user_id, trigger_type, channel)
);

CREATE TABLE channel_identities (   -- verified destinations, double opt-in
  id UUID PRIMARY KEY, user_id UUID, channel TEXT,
  identifier TEXT,                  -- email | telegram chat_id | push endpoint
  push_keys JSONB,                  -- p256dh/auth for Web Push
  verified_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ
);

CREATE TABLE custom_alert_rules (   -- FR-929
  id UUID PRIMARY KEY, user_id UUID, symbol TEXT,
  rule_type TEXT,                   -- price_above|price_below|pct_move|
                                    -- indicator_cross|volume_spike
  params JSONB, active BOOL, last_fired_at TIMESTAMPTZ
);

CREATE TABLE mcp_traces (
  id UUID PRIMARY KEY, run_id UUID, server TEXT, tool TEXT,
  args JSONB, latency_ms INT, cache_hit BOOL, error TEXT, ts TIMESTAMPTZ
);
```

**Retention:** 1m candles 90d then downsampled; raw ticks 7d; MCP traces 30d; notifications 1y and delivery rows 90d; recommendations and outcomes kept forever — they are the accuracy record.

### 5.3 MCP tool catalogue

**Packaged as two physical servers, not eleven** (`mcp_servers/registry.py`).
An earlier version of this spec declared one MCP server per domain below —
eleven processes to launch, supervise, version and connect, for no benefit:
the thing that actually enforces least privilege is the **domain tag on each
tool**, not which process serves it. The domains are unchanged and named
exactly as the old servers were; `AGENT_PERMISSIONS` and `ScopedClient` still
grant and check access per domain. What changed is packaging:

| Physical server | Carries | Trust boundary |
|---|---|---|
| `alphadesk-data` | market-data, technical, fundamentals, news, risk, algo, backtest | **read-only.** Nothing here has a side effect, so it is safe to expose widely and trivially cacheable |
| `alphadesk-desk` | portfolio, research, memory, notify | **stateful.** Every write in the system lives here, behind explicit grants |

Run one: `python -m alphadesk.mcp_servers.runner data` · `python -m alphadesk.mcp_servers.runner desk`

Tools by domain (§5.3.1 grants agents access per domain, unaffected by which server carries it):

| Domain | Tools |
|---|---|
| `market-data` | `get_quote(symbols[])`, `get_candles(symbol, tf, from, to)`, `get_universe(index)`, `get_market_status()`, `get_trading_calendar(from, to)`, `get_scrip_status(symbol)` → circuit band, ASM/GSM, F&O ban, impact cost |
| `technical` | `get_indicators(symbol, tf)`, `detect_patterns(symbol, tf)`, `get_support_resistance(symbol)`, `multi_tf_trend(symbol)` |
| `fundamentals` | `get_financials(symbol)`, `get_ratios(symbol)`, `peer_comparison(symbol)`, `get_earnings_calendar(symbol)` |
| `news` | `get_news(symbol, since)`, `get_sentiment(symbol, window)`, `get_events(symbol)`, `search_similar(query)` (pgvector) |
| `risk` | `compute_var(portfolio, conf)`, `position_size(symbol, capital, risk_pct)`, `correlation_matrix(symbols[])`, `stress_test(portfolio, scenario)` |
| `portfolio` | `get_positions(user)`, `get_pnl(user)`, `upsert_position(...)`, `get_exposure(user)` |
| `backtest` | `run_backtest(strategy, from, to)`, `replay_run(run_id)` |
| `research` | `web_search(query, tier_filter)`, `fetch_document(url)` → parsed text, `get_filings(symbol, type)` (annual report, quarterly, announcements), `get_concall_transcript(symbol, quarter)`, `get_dossier(symbol)` (read cached), `save_dossier(symbol, payload)` (write, research agent only), `diff_dossier(symbol, v1, v2)` |
| `algo` | `screen(universe, preset)`, `rank(symbols[], horizon)` → factor + ML scores, `get_regime()`, `detect_patterns(symbol)`, `forecast_vol(symbol)`, `build_evidence_pack(symbol, agent)` — the deterministic engine every agent's input comes from |
| `memory` | `recall(scope, agent, regime, k)`, `get_symbol_beliefs(symbol)`, `write_memory(...)` (**nightly scorer only — agents have no write access**), `flag_wrong(memory_id)` |
| `notify` | `get_user_prefs(user)`, `get_recent(user, window)` — **read-only to every agent.** No agent, including the Chief, may enqueue a notification: alerts are owned entirely by the deterministic trigger engine so that no alert can originate from a model decision. |

#### 5.3.1 Per-agent tool permissions (least privilege)

Each agent gets an MCP client bound to only its permitted tools. A call outside the allow-list is rejected at the client layer and logged as a violation — an agent physically cannot wander outside its mandate, so its scorecard stays an independent signal rather than a correlated echo of the others.

| Agent | market-data | technical | fundamentals | news | risk | portfolio | research | algo | memory | notify |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Technical | R | R | — | — | — | — | — | R | R | — |
| Fundamental | R | — | R | — | — | — | R (dossier) | R | R | — |
| News & Sentiment | R | — | — | R | — | — | — | R | R | — |
| Macro & Sector | R | — | R (sector agg) | R | — | — | — | R | R | — |
| Risk | R | R | — | — | R | R | — | R | R | — |
| **Research** | R | — | R | R | — | — | **R + W** | — | R | — |
| **Chief Decision** | — | — | — | — | R (checks) | R | R (dossier) | — | R | — |
| *nightly scorer (job, not agent)* | — | — | — | — | — | R | — | R | **W** | — |

`R` = read tools, `W` = write tools, `—` = no access. Independence is a design requirement, not an accident: if every agent could see everything, the five scores would collapse into one opinion and the accuracy-weighted fusion in §4.4 would be measuring nothing.

**Contract rules:** every tool returns `{data, as_of, source, cache_hit}`; hard 2s timeout; read tools are pure and cacheable by `(tool, args, candle_bucket)`.

### 5.4 Agent I/O contract (identical shape for all five)

```jsonc
// input
{ "symbol": "RELIANCE", "horizon": "swing", "as_of": "2026-09-01T10:15:00+05:30",
  "context": { "market_regime": "risk_on", "sector": "Energy",
               "portfolio_exposure": { "Energy": 0.22 } } }

// output (JSON-schema enforced)
{ "agent": "technical", "symbol": "RELIANCE", "agent_version": "1.3.0",
  "score": 78, "confidence": 0.72, "stance": "bullish",
  "key_points": [
    {"claim": "Broke 200-EMA on 2.4x average volume", "cites": ["f2","f3"]},
    {"claim": "Prior breakout here failed at 1450",    "cites": ["m1"]}
  ],
  "evidence": { "rsi14":     {"v": 61.2, "src": "technical.get_indicators", "as_of": "..."},
                "vol_ratio": {"v": 2.4,  "src": "technical.get_indicators", "as_of": "..."} },
  "levels": { "entry_low": 1442, "entry_high": 1461, "invalidation": 1398 },
  "risks": ["Extended above the 20-EMA; pullback likely"],
  "abstain": false }
```

Every claim cites fact IDs (`f*`) or memory IDs (`m*`) drawn from the Evidence Pack it was given (§7). The validator rejects any uncited claim, unknown ID, or number that disagrees with the fact table.

`abstain: true` when evidence is insufficient — an honest abstention removes that agent's weight instead of adding noise. This is one of the biggest accuracy levers in the system.

### 5.5 Chief Decision Agent — algorithm

```python
def decide(symbol, outputs, ctx, weights):
    active = [o for o in outputs if not o.abstain and o.valid]
    if len(active) < 3:
        return Verdict(action="WATCH", reason="insufficient agent coverage")

    w = {o.agent: weights[o.agent][ctx.regime] * o.confidence for o in active}
    conviction = sum(w[o.agent] * o.score for o in active) / sum(w.values())

    dispersion   = stdev(o.score for o in active)
    conviction  -= DISPERSION_PENALTY * max(0, dispersion - 15)   # honest uncertainty

    for veto in HARD_VETOES:                                      # non-negotiable
        if veto.triggers(symbol, outputs, ctx):
            return Verdict(action="AVOID", reason=veto.name)

    risk = next(o for o in active if o.agent == "risk")
    rr   = (risk.target1 - entry) / (entry - risk.stop_loss)
    if rr < MIN_RR:                                               # default 1.8
        return Verdict(action="WATCH", reason=f"R:R {rr:.2f} below floor")

    action = ("BUY"        if conviction >= 75 else
              "ACCUMULATE" if conviction >= 60 else
              "WATCH"      if conviction >= 45 else "AVOID")

    return Verdict(action, conviction, entry, risk.stop_loss,
                   risk.target1, risk.target2, rr,
                   thesis=llm_synthesise(active),    # narrative only, no new numbers
                   breakdown={o.agent: (o.score, w[o.agent]) for o in active})
```

Top 10 = highest conviction, subject to portfolio constraints: max 3 per sector, pairwise correlation < 0.8, aggregate risk within the user's budget.

### 5.6 Position health score (hot path, no LLM)

```
health = 0.30 · technical_state    # price vs entry, EMA stack, trend intact
       + 0.20 · momentum           # RSI/MACD slope, relative strength
       + 0.20 · thesis_intact      # original agent drivers still true
       + 0.15 · news_sentiment     # decayed, materiality-weighted
       + 0.15 · risk_headroom      # distance to stop, vol regime, sector exposure

EXIT  if health < 35, or stop breached, or thesis_intact < 0.3
TRIM  if 35 ≤ health < 50, or position > 1.5× target weight
HOLD  if 50 ≤ health < 70
ADD   if health ≥ 70 and price is in a valid re-entry zone and risk budget allows
```

Recomputed on every candle close and immediately on any stop/target/event trigger. The LLM writes the *explanation* asynchronously; the *verdict* never waits for it.

### 5.7 Notification pipeline

```
price tick / candle close / agent run / event
        │
        ▼
┌──────────────────┐   evaluates deterministic rules per open position,
│ TRIGGER ENGINE   │   watchlist item and custom rule. No LLM. < 200 ms.
│ (hot path)       │   Emits a *state*, not an event: {user, symbol,
└────────┬─────────┘   trigger, state_hash}
         ▼
┌──────────────────┐   fires only when state_hash CHANGES → one notification
│ TRANSITION GUARD │   per real transition, never one per tick (FR-927)
└────────┬─────────┘
         ▼
┌──────────────────┐   dedup_key seen in cooldown window? → suppress
│ DEDUP + THROTTLE │   over max_per_hour? → collapse into a grouped digest
│ (Redis)          │   CRITICAL bypasses both
└────────┬─────────┘
         ▼
┌──────────────────┐   per-user, per-trigger, per-channel matrix +
│ PREFERENCE +     │   severity floor + quiet hours (Asia/Kolkata) +
│ QUIET HOURS      │   session awareness. Suppressions are LOGGED with a
└────────┬─────────┘   reason, never dropped silently.
         ▼
┌──────────────────┐   persist notification row → enqueue one delivery row
│ NOTIFICATION     │   per channel on Redis Streams
│ STORE + QUEUE    │
└────────┬─────────┘
         ├──► in-app worker  → WS push to `alerts.{user}`      (< 200 ms)
         ├──► web-push worker → VAPID / browser push           (< 1 s)
         ├──► email worker    → SES/SMTP, templated + digest   (< 5 s)
         └──► telegram worker → bot sendMessage                (< 5 s)
                    │
                    ▼
        retry 3× exponential backoff → dead-letter queue + admin alarm
                    │
                    ▼
        LLM explanation job (async, non-blocking) patches
        notification.explanation and pushes an update over WS
```

**Design rules**

- The alert *decision* is deterministic code; the LLM only writes prose **after** delivery. A CRITICAL alert never waits on a model call.
- `dedup_key = sha1(user_id | symbol | trigger_type | state_bucket)`; unique index plus a Redis cooldown key gives idempotency even across worker restarts.
- Escalation is state-based: HOLD→TRIM notifies; TRIM→TRIM does not; TRIM→EXIT notifies again.
- Quiet hours and rate limits apply per channel, so in-app stays complete while push stays quiet.
- Grouped digests are assembled from suppressed rows, so nothing is ever lost — only batched.
- Every delivery attempt is recorded, making "did the user actually get warned?" an auditable question.

### 5.8 API surface (selected)

```
POST /auth/login                       → JWT
GET  /api/universe?index=nifty500
POST /api/analysis/run                 → {run_id}     (trigger a fresh cycle)
GET  /api/analysis/{run_id}
GET  /api/picks/top10?horizon=swing&risk=moderate
GET  /api/stocks/{symbol}/detail       → chart data + 5 agent panels
GET  /api/stocks/{symbol}/candles?tf=1d&from=&to=
GET  /api/portfolio                    → positions + live P&L + health
POST /api/portfolio/positions
GET  /api/portfolio/risk               → VaR, beta, concentration, correlation
GET  /api/portfolio/rebalance
GET  /api/notifications?unread=true&severity=
POST /api/notifications/{id}/read | /snooze
GET  /api/notifications/prefs      | PUT /api/notifications/prefs
POST /api/notifications/channels           → add email/telegram/push (double opt-in)
POST /api/notifications/channels/{id}/verify | DELETE (revoke)
POST /api/notifications/test               → send a test alert on a channel
GET  /api/alerts/rules | POST /api/alerts/rules      (custom user rules)
GET  /api/accuracy?agent=&window=90d
GET  /api/mcp/servers   |   /api/mcp/traces?run_id=
POST /api/backtest

WS   /ws/stream   channels: quotes.{symbol} · alerts.{user} · picks.updated
                            position.health.{user} · agent.progress.{run_id}
```

**Market-calendar guard:** every live endpoint returns `market_status` (`pre_open | open | closed | holiday`) so the UI can label stale data honestly instead of showing a frozen price as if it were live.

### 5.9 Frontend component map

```
src/
  pages/          Dashboard · Picks · StockDetail · Portfolio · Risk ·
                  Notifications · Settings · McpConsole · Accuracy
  components/
    notify/       NotificationBell · NotificationInbox · AlertToast ·
                  SeverityChip · ChannelPrefMatrix · QuietHoursPicker ·
                  CustomRuleBuilder · DeliveryStatusBadge
    chart/        CandleChart · IndicatorPane · AnnotationLayer (entry/SL/target/patterns)
    picks/        PickCard · ConvictionBar · AgentRadar · DisagreementBadge
    research/     DossierView · BullBearSplit · CitationChip · SourceTierBadge ·
                  MoatMeter · DossierDiff · ResearchProgress
    portfolio/    PositionRow · HealthGauge · VerdictChip · AllocationDonut
    risk/         VarPanel · CorrelationHeatmap · StressScenario
    mcp/          ServerStatusGrid · ToolCatalog · TraceTimeline · LatencyHistogram
    agents/       AgentPanel · ReasoningTrace · ConfidenceMeter · EvidenceTable
  hooks/          useWebSocket · useLiveQuotes · usePortfolioStream ·
                  useAgentProgress · useNotifications · usePushSubscription
  store/          quotesStore · portfolioStore · notificationStore · uiStore
  sw.ts           service worker — Web Push receive + click-through deep link
```

**UX rules:** streaming numbers update in place (no layout shift); every AI claim renders with an evidence chip (`value · source · as_of`); staleness is shown, never hidden; agent disagreement is a first-class visual, not an averaged-away detail.

### 5.10 Service / repo layout

```
alphadesk/
  services/
    ingest/          broker WS client (read-only), normaliser, gap backfill,
                     NSE calendar + bhavcopy reconciliation, CA adjustment
    compute/         indicator engine, Stage-1 screener, pattern detection,
                     regime classifier, volatility forecast, anomaly detection
    algo/            factor model, ML ranker (train + serve), calibration,
                     evidence_pack builder, output validator
    memory/          nightly memory writer, decay/TTL job, contradiction
                     resolver, retrieval service
    orchestrator/    asyncio fan-out, typed state machine, fusion, critic (NOT LangGraph - see 5.11.1)
    research/        LangGraph worker (the one place it earns its cost),
                     dossier builder, citation validator,
                     source tiering, freshness scheduler, budget guard
    portfolio/       P&L, health scoring, verdicts, rebalance
    notify/          trigger engine, transition guard, dedup/throttle,
                     preference resolver, channel workers, templates
    api/             FastAPI REST + WS hub
    scoring/         nightly outcome evaluation + weight recomputation
  mcp_servers/       market_data/ fundamentals/ news/ technical/ risk/
                     portfolio/ research/ algo/ memory/ backtest/ notify/
  ml/                features/, training/, registry/, walk_forward_eval/
  agents/            prompts/, schemas/, permissions.py (tool allow-lists),
                     technical.py, fundamental.py, news.py, macro.py, risk.py,
                     research.py, chief.py, critic.py
  frontend/          React app
  db/                migrations (alembic)
  backtest/          replay engine, metrics
  infra/             docker-compose.yml, k8s/, grafana dashboards
```

---

### 5.11 Orchestration runtime

#### 5.11.1 Why not LangGraph in the fast lane

The live cycle is a 3-node DAG — *fan out to 5 analysts → fuse → critic* — under a hard 5s budget. LangGraph is built for long, branching, resumable workflows. Using it here costs framework overhead inside the latency budget, opaque stack traces when an agent times out, and a dependency upgrade treadmill, in exchange for control flow we can write in ~300 lines and test directly. **LangGraph stays for the Research Agent**, where multi-step loops, checkpointing and mid-run resumability genuinely pay.

#### 5.11.2 Runtime guarantees (previously unspecified)

| ID | Rule |
|---|---|
| ORCH-1 | **Hard deadline with cancellation.** The cycle runs under `asyncio.wait(timeout)`; agents still in flight at the deadline are *cancelled*, not merely ignored, so no orphaned request keeps burning tokens. |
| ORCH-2 | **Quorum.** Proceed at ≥4 of 5 analysts; below 3, publish `WATCH` with `insufficient coverage` rather than a low-confidence guess. |
| ORCH-3 | **Run idempotency.** `run_key = hash(universe, horizon, candle_ts)`; a duplicate trigger returns the existing run instead of starting a second one. |
| ORCH-4 | **Global retry budget** per run (default 3). Retries are drawn from one shared pool, so a flapping vendor cannot cause a retry storm. |
| ORCH-5 | **Adaptive micro-batching.** Analysts process symbols in batches of ~5 per LLM call rather than one call per symbol: 15 requests per cycle instead of 75, same output schema, far less rate-limit pressure. Batch size auto-shrinks on latency regression. |
| ORCH-6 | **Model fallback ladder.** Opus → Sonnet → Haiku on rate-limit/5xx, and finally algo-only mode (FR-206). Degradation is logged and shown in the UI, never silent. |
| ORCH-7 | **Prompt-cache layout.** Static instruction block first, then per-agent rubric, then the volatile Evidence Pack last — so the cacheable prefix stays byte-identical across symbols. |
| ORCH-8 | **Backpressure.** If queue depth exceeds the threshold, cycles are *shed* (skip this candle) rather than queued into an ever-growing backlog; shed cycles are counted. |
| ORCH-9 | **Streaming progress** — per-agent state (`pending → running → done/failed/abstained`) pushed over `agent.progress.{run_id}` so the UI shows work happening, not a spinner. |
| ORCH-10 | **Concurrency caps** per vendor and per model, with a token-bucket limiter shared across workers via Redis. |

### 5.12 Data-integrity rules (correctness gaps closed)

| ID | Rule | Why it matters |
|---|---|---|
| DI-1 | **As-of enforcement at the data layer.** Every query is bounded by the run's `as_of`; a candle that has not closed and a news item published after `as_of` are invisible. Enforced in the repository layer and asserted by a leakage test, not left to caller discipline. | The single most common way a backtest lies. |
| DI-2 | **Point-in-time index membership.** `index_membership_history(symbol, index, from_date, to_date)` — backtests use the universe *as it was*, not today's Nifty 500. | Removes survivorship bias, which silently inflates every historical result. |
| DI-3 | **Corporate actions adjust open positions.** On a bonus/split ex-date, the user's `qty`, `avg_price`, `stop_loss` and `target` are adjusted automatically and an informational notification is sent. | Without this, a 1:1 bonus halves the price and fires a **false stop-loss alert** on every holding. |
| DI-4 | **ISIN is the stable identity.** Symbol changes, mergers and renames map through ISIN; history follows the ISIN, not the ticker string. | NSE tickers change; naive symbol keys silently split a stock's history in two. |
| DI-5 | **Delisting / suspension handling.** A suspended or delisted scrip freezes its position with a clear status instead of showing a stale LTP as live P&L. | |
| DI-6 | **News timestamp integrity.** Ranking and backtests use `published_at`, never `ingested_at`. | Prevents future news leaking into past decisions. |

### 5.13 Real-time transport optimisation

| ID | Rule |
|---|---|
| RT-1 | **Coalesced ticks.** Quotes are batched per client on a 250ms flush, sent as one delta frame rather than one message per tick — the difference between 500 messages/sec/client and 4. |
| RT-2 | **Subscription-scoped fan-out.** A client receives only the symbols currently on screen; the WS hub keeps an inverted index symbol → subscribers. |
| RT-3 | **Delta encoding + compression** (permessage-deflate); full snapshot on connect and on gap detection only. |
| RT-4 | Per-client subscription cap and server-side throttling to bound worst-case fan-out. |
| RT-5 | Redis pub/sub for cross-gateway distribution, so WS gateways scale horizontally without sticky sessions. |

---

## 6. Algorithm Layer (deterministic — no LLM)

> **Design law:** *Algorithms produce every number. The LLM produces judgement and prose, and only ever sees pre-digested facts.*
>
> This single rule is the fix for both problems at once — **latency**, because numeric work runs in milliseconds instead of seconds, and **hallucination**, because a model that is never handed raw data cannot misread it.

### 6.1 Who does what

| Task | Owner | Why |
|---|---|---|
| Indicators, patterns, S/R levels | **Algorithm** | Geometry and arithmetic. A model "eyeballing" a chart is guesswork. |
| Screening and candidate ranking | **Algorithm** | 50ms vs 8s, and it learns from real outcomes. |
| Volatility, stops, targets, position size | **Algorithm** | Money math must be reproducible and testable. |
| VaR/CVaR, correlation, concentration | **Algorithm** | Standard quantitative finance, no judgement needed. |
| Regime classification | **Algorithm** | Computable from VIX, breadth and index trend. |
| Alert triggers | **Algorithm** | Must fire in < 1s and never miss. |
| Reading filings, concalls, news, guidance | **LLM** | Genuine language understanding. |
| Resolving analyst disagreement | **LLM** | Genuine judgement. |
| Explaining *why*, writing the thesis | **LLM** | Genuine synthesis. |
| Veto on qualitative red flags | **LLM** | Governance, litigation, management credibility. |

### 6.2 Algorithm catalogue

| ID | Algorithm | Method | Latency |
|---|---|---|---|
| ALG-1 | **Rule screener** | vectorised pandas filters over the universe snapshot | < 2 s / 500 |
| ALG-2 | **Indicator engine** | RSI, MACD, EMA stack, ADX, ATR, Bollinger, VWAP, OBV, relative strength — incremental update per candle | < 20 ms / symbol |
| ALG-3 | **Pattern detection** | pivot/ZigZag structure → breakout, flag, double top/bottom, head & shoulders, triangle; S/R by pivot clustering + volume profile. **Pure geometry, deterministic, unit-tested against labelled examples.** | < 30 ms |
| ALG-4 | **Regime classifier** | rules on India VIX bucket, % of Nifty 500 above 200-EMA (breadth), index vs 200-EMA, advance/decline — optional 3-state HMM upgrade | < 10 ms |
| ALG-5 | **Factor model** | cross-sectional z-scores: momentum (12-1), quality (ROCE, accruals, D/E), value (EV/EBITDA, P/B percentile-in-sector), low-vol, growth → weighted composite, sector-neutralised | < 20 ms / 500 |
| ALG-6 | **ML ranker** | LightGBM binary classifier → **P(hits +2R before −1R within horizon)**. Trained on the platform's own `recommendation_outcomes` history. | < 50 ms / 50 |
| ALG-7 | **Volatility forecast** | EWMA + GARCH(1,1) → forward vol, feeding stop distance instead of trailing ATR alone | < 20 ms |
| ALG-8 | **Position sizing** | risk-budget: `qty = (capital × risk_pct) / (entry − stop)`, capped by fractional-Kelly, impact cost and sector limits | < 5 ms |
| ALG-9 | **Portfolio risk** | historical + parametric VaR/CVaR (95/99), beta, max drawdown, stress scenarios | < 100 ms |
| ALG-10 | **Correlation clustering** | hierarchical clustering on 60-day returns → max 1 pick per cluster in the Top 10 | < 50 ms |
| ALG-11 | **Calibration** | isotonic regression mapping raw score → true probability, refit weekly (this is what makes "72% confidence" mean 72%) | < 5 ms |
| ALG-12 | **Position health score** | weighted formula in §5.6 | < 10 ms |
| ALG-13 | **Trigger engine** | state-transition evaluation for all alerts | < 200 ms |
| ALG-14 | **Anomaly detection** | volume/price/delivery-% z-scores → unusual activity flag | < 20 ms |

### 6.3 ML ranker (ALG-6) — the piece that replaces LLM ranking

| | |
|---|---|
| **Label** | 1 if the setup hit +2R before −1R inside the horizon, else 0 — computed automatically by the outcome scorer (FR-601) |
| **Features** | technical (RSI, MACD histogram, distance from 20/50/200-EMA, ADX, ATR%, RS vs Nifty, volume z-score, distance from 52-week high) · fundamental (sector-relative P/E percentile, ROCE, D/E, revenue growth, last-4Q earnings surprise) · flow (delivery %, FII/DII sector flow) · regime (VIX bucket, breadth, index trend) · event (days to results, ASM/GSM flag) · sentiment (materiality-weighted 7-day score) |
| **Validation** | walk-forward, purged time-series CV with an embargo window — **no look-ahead, no leakage** |
| **Retraining** | weekly, champion/challenger. A challenger is promoted only if it beats the champion out-of-sample; promotions are logged. |
| **Cold start** | until ~1,000 labelled outcomes exist, ranking = factor composite (ALG-5) only; ML weight phases in as the sample grows |
| **Guardrail** | the ML score is a *ranking* input, never the sole decision. Hard vetoes and the Chief Agent still sit above it. |

### 6.3.1 This is supervised learning, not reinforcement learning

Worth stating plainly, because the outcome-feedback loop is easy to mistake for RL:

| | This system | What RL would need |
|---|---|---|
| Signal | a **label** — did the setup hit +2R before -1R | a **reward** shaped over a trajectory |
| Decision structure | one independent prediction per candidate | a sequential policy where each action changes the next state |
| Wrong prediction | simply another training row | a negative reward that updates a policy |
| Machinery | a classifier and a validation split | an environment, a reward model, exploration, and a great deal of variance |

The labels here are clean and immediately available, and ranking a stock does not change the market state for the next ranking. That makes **supervised learning the correct choice**, not a compromise. RL would add an environment simulator and a reward model to solve a problem that does not exist here.

Do not describe the feedback loop as reinforcement learning.

### 6.4 What this buys

| | Before (LLM-first) | After (algo-first) |
|---|---|---|
| Symbols reaching the LLM | 50 | **15** |
| Full cycle latency | ~8 s | **~4 s** |
| LLM cost per cycle | baseline | **≈ −70%** |
| Ranking improves over time | no | **yes — learns from outcomes** |
| Works with the LLM down | no | **yes (FR-206 algo-only mode)** |
| Invented numbers | possible | **structurally prevented — nothing numeric is generated by a model** |
| Misread facts, bad causal reasoning, injected instructions | possible | **still possible** — see the honesty note below |

### 6.5 Statistical rigour (accuracy gaps closed)

| ID | Rule | Why |
|---|---|---|
| STAT-1 | **India transaction-cost model** applied to every backtest and every reported return: brokerage, STT, exchange charges, SEBI fee, stamp duty, GST, DP charges, plus slippage from modelled impact cost. Round-trip delivery cost is ~0.25–0.35% — configurable, not hard-coded. | A 1.5% "winning" swing trade can be a loss after costs. Ignoring them makes every backtest fiction. |
| STAT-2 | **Shrinkage on agent weights.** Beta-Binomial posterior shrunk toward the global prior; a regime slice with 12 samples cannot swing the fusion weights. | Regime-sliced accuracy has tiny samples early on — raw hit-rates there are noise, not skill. |
| STAT-3 | **Minimum-N gate.** A weight is only used once its slice has ≥ N observations (default 50); below that it falls back to the parent slice, then to a uniform prior. | |
| STAT-4 | **Multiple-testing discipline** on factor selection: factors are fixed in advance from published literature, not searched over the data; any new factor requires out-of-sample confirmation. | Stops the factor model from being reverse-engineered out of noise. |
| STAT-5 | **Benchmark-relative scoring.** Every recommendation is scored against the Nifty 500 return over the same window — alpha, not just "went up". | In a bull market a coin flip looks like skill. |
| STAT-6 | **Regime-stratified reporting.** Accuracy is always published sliced by regime, never as one flattering blended number. | |

---

## 7. Evidence Packs — the anti-hallucination contract

The root cause of both slowness and hallucination is the same: **dumping raw data into a prompt.** Send 500 candles, 40 news articles and a financial statement, and the model is slow, expensive, and free to misread any of it.

So agents are **never given raw data**. Deterministic code computes everything first and hands over a small, fixed-schema fact sheet.

### 7.1 The pack

```jsonc
// what an analyst agent actually receives — ~1.5 KB, not 200 KB
{
  "symbol": "RELIANCE", "as_of": "2026-09-01T10:15:00+05:30",
  "regime": "risk_on", "sector": "Energy",
  "facts": [
    {"id":"f1","metric":"rsi14","value":61.2,"unit":"","src":"technical.get_indicators","as_of":"..."},
    {"id":"f2","metric":"close_vs_ema200","value":4.7,"unit":"%","src":"technical.get_indicators","as_of":"..."},
    {"id":"f3","metric":"volume_ratio_20d","value":2.4,"unit":"x","src":"technical.get_indicators","as_of":"..."},
    {"id":"f4","metric":"pattern","value":"breakout_confirmed","src":"technical.detect_patterns","as_of":"..."},
    {"id":"f5","metric":"ml_probability","value":0.68,"src":"alg.ranker.v7","as_of":"..."}
  ],
  "memories": [
    {"id":"m1","type":"episodic","text":"Previous breakout call on this symbol failed at 1450 (Feb 2026)","confidence":0.8}
  ],
  "token_budget": 1500
}
```

### 7.2 Rules

| ID | Rule | Pri |
|---|---|---|
| FR-701a | An agent receives **only** an Evidence Pack. No raw candle series, no full article bodies, no unparsed statements. | P0 |
| FR-702a | Every fact carries `id`, `value`, `src`, `as_of`. News reaches the LLM as top-K deduped headlines with materiality **already computed**, never as full text. | P0 |
| FR-703a | Agent output must **cite fact IDs**: `{"claim": "...", "cites": ["f2","f3"]}`. | P0 |
| FR-704a | **Output validator** (deterministic, post-generation): any cited ID that does not exist → reject. Any number in the output that does not match a fact value within tolerance → reject. One retry, then the agent abstains. | P0 |
| FR-705a | The UI **re-substitutes** numbers from the fact table when rendering. The model's prose is templated around verified values, so a displayed number is never model-generated. | P0 |
| FR-706a | Hard per-agent input token budget (default 1,500). Exceeding it truncates by fact priority, never silently. | P0 |
| FR-707a | Rejected outputs are logged with the offending claim — hallucination rate becomes a **tracked metric on the Grafana dashboard**, not an unknown. | P0 |

**What this closes, and what it does not.** A model that never sees a raw number cannot invent one, and a claim that cannot cite a fact ID never reaches the user. That eliminates *numeric* hallucination as a class.

It does **not** eliminate qualitative failure. The following remain possible and are not fully mitigated:

- misreading a fact that is correctly cited
- unsupported causal claims built from real numbers
- misleading synthesis or emphasis
- citing the wrong fact for a claim
- reasoning over a fact that is stale but technically valid
- **prompt injection** from untrusted source material (§7.3)

The honest formulation is therefore: **numeric hallucination is structurally prevented; qualitative hallucination is constrained and measured, but not eliminated.** Any claim stronger than that is wrong.

---

## 8. Memory Layer

Today every agent wakes up amnesiac. `agent_accuracy` is *statistical* memory (it tunes weights), but no agent can recall **what happened last time on this specific stock**.

### 8.1 Four memory types (`memory` MCP server, Postgres + pgvector)

| Type | Holds | Example | Written by |
|---|---|---|---|
| **Episodic** | past calls on a symbol + outcome | "3 of the last 4 breakout calls here failed at the same level" | nightly outcome scorer |
| **Semantic** | learned facts about a symbol | "gaps hard on results", "thin liquidity, high impact cost" | nightly aggregation |
| **Procedural** | what works per regime | "momentum signal inverts when VIX > 20" | weekly accuracy analysis |
| **User** | preferences and behaviour | "ignores MEDIUM alerts", "won't hold smallcaps" | user actions + explicit settings |

```sql
CREATE TABLE agent_memories (
  id UUID PRIMARY KEY, scope TEXT,          -- symbol|sector|regime|global
  scope_key TEXT, agent TEXT, memory_type TEXT,
  content TEXT, embedding VECTOR(1024),
  confidence NUMERIC,                       -- 0..1, from outcome evidence
  evidence_count INT, supporting_run_ids UUID[],
  created_at TIMESTAMPTZ, last_confirmed_at TIMESTAMPTZ,
  expires_at TIMESTAMPTZ, superseded_by UUID
);
CREATE TABLE user_memories (
  id UUID PRIMARY KEY, user_id UUID, memory_type TEXT,
  content TEXT, confidence NUMERIC, source TEXT,   -- explicit|inferred
  created_at TIMESTAMPTZ, expires_at TIMESTAMPTZ
);
```

### 8.2 Rules — memory is dangerous without them

| ID | Rule | Pri |
|---|---|---|
| FR-801a | **Outcome-verified writes only.** Memories are written by the nightly scoring job from *what actually happened*, never mid-run from an agent's own opinion. An agent cannot write its beliefs into its own future. | P0 |
| FR-802a | Every memory carries a **confidence** and an `evidence_count`; a memory below the confidence floor is not retrieved. | P0 |
| FR-803a | **Recency decay + TTL.** Confidence decays with age; a memory not reconfirmed expires. Markets change; permanent memory is a bug. | P0 |
| FR-804a | **Retrieval is bounded**: top-K (default 5) by `(symbol, agent, regime)` relevance × confidence × recency, hard token cap. Memory is injected as `memories[]` **inside the Evidence Pack** and obeys the same citation rules. | P0 |
| FR-805a | **Contradiction handling:** a contradicting belief supersedes an existing one only after **accumulated counter-evidence** — at least `MIN_EVIDENCE` contradicting observations *and* a higher confidence than the memory it replaces. A single opposing outcome never overturns a belief built from many; it decays the incumbent's confidence instead. | P0 |
| FR-806a | Memory is **auditable and editable** — the UI shows what the system "believes" about a symbol, and a user can flag a memory as wrong. | P1 |
| FR-807a | User memory is PII and deleted with the account (NFR-505). | P0 |

**Why it matters:** the same setup that failed twice on the same stock at the same level should not be recommended a third time with equal confidence. That is exactly the kind of learning statistical weights alone cannot capture.

---

## 9. Delivery Plan

| Phase | Weeks | Deliverable |
|---|---|---|
| **P0 — Foundation** | 1–2 | Docker stack, DB schema, NSE scrip master + trading calendar, read-only broker ingest, candle store, quotes WS end to end |
| **P1 — Hot path** | 3–4 | Indicator engine, corporate-action adjustment, pattern detection (ALG-3), regime classifier, Stage-1 screener, React chart + dashboard skeleton |
| **P1b — Algorithm layer** | 5–6 | Factor model, volatility forecast, sizing, VaR, correlation clustering, `algo` MCP server, **Evidence Pack builder + output validator**, algo-only mode publishing a ranked list end to end |
| **P2 — MCP + analysts** | 7–9 | 11 MCP servers with per-agent permission scoping, 5 analyst agents on Evidence Packs, schema + citation validation, MCP console |
| **P2b — Research agent** | 10–11 | `research` MCP server (search, filings, concall transcripts, PDF parse), dossier builder, citation validator + source tiering, freshness scheduler, Research tab in the UI |
| **P3 — Decision layer** | 12–13 | Chief Agent, fusion + vetoes (incl. circuit/ASM/GSM/ban) + critic, dossier as qualitative context, Top-10 screen with evidence |
| **P4 — Portfolio** | 14–15 | Positions, live P&L, health scoring, ADD/HOLD/TRIM/EXIT, risk centre |
| **P5 — Notifications** | 16–17 | Trigger engine, transition guard, dedup/throttle/quiet hours, in-app + Web Push + email + Telegram, preference matrix, Notification Center, digests |
| **P6 — Accuracy loop** | 18–19 | Outcome scoring, per-agent weights, calibration, backtest harness, accuracy dashboard |
| **P6b — ML ranker + memory** | 20–21 | LightGBM ranker trained on accumulated outcomes (ALG-6), walk-forward eval, MLflow champion/challenger, `memory` MCP server, nightly memory writer with decay/TTL/contradiction handling |
| **P7 — Hardening** | 22–23 | Load test (5k symbols / 10k clients), notification fan-out load test, observability, security, disclaimers, CI architectural test proving no order-placement path exists |

> **Sequencing note:** the ML ranker and the memory layer are *deliberately last*. Both learn from `recommendation_outcomes`, which does not exist until the system has been publishing picks for several weeks. Until then, Stage-2 ranking runs on the factor composite (ALG-5) alone and memory is empty — both are designed to degrade cleanly to that. Building them earlier would mean training on nothing.

**Definition of done for v1:** full cycle published in **< 5s** (and < 2.5s in algo-only mode); portfolio health under 500ms; a CRITICAL alert delivered in under 1s with a recorded delivery status; hallucination rate tracked and near zero by construction; a 90-day measured accuracy report published in-app; every number traceable to its source; and zero code paths capable of placing an order.

---

## 10. Key Risks

| Risk | Mitigation |
|---|---|
| Vendor rate limits / data cost | Candle-bucket caching, batched subscriptions, a single normaliser, adapter pattern for a second vendor |
| LLM latency blowing the 8s budget | Quorum at 4/5, parallel fan-out, hard timeouts, cached tool results, small models for specialists |
| LLM hallucinating numbers | **Structurally prevented:** the model never receives raw data (Evidence Packs, §7), every claim must cite a fact ID, every number is validated against the fact table, and the UI re-substitutes verified values. Rejection rate is a tracked metric |
| ML ranker overfitting / leakage | Walk-forward purged CV with embargo, champion/challenger promotion on out-of-sample only, feature-importance review, factor-composite fallback, and the ranker is never the sole decision-maker |
| Memory poisoning or drift | Outcome-verified writes only (agents cannot write to their own future), confidence floors, recency decay + TTL, supersession on contradiction, and a user-visible/editable belief list |
| Algo and LLM disagreeing | Disagreement is logged and surfaced, not hidden; the hard vetoes and R:R floor apply regardless of which side is more confident |
| Overfitting to a bull regime | Regime-sliced accuracy weights; backtest across 2018–2026 including drawdowns |
| Users treating output as advice | Disclaimers, calibrated confidence, always-visible invalidation levels, legal review |
| Data gaps / vendor outage | Gap backfill, EOD bhavcopy reconciliation, last-good-value with visible staleness, degraded mode |
| **Notification fatigue** — users mute everything and then miss the one that mattered | Severity floors, state-transition-only firing, dedup + hourly caps, grouped digests, per-symbol mute, and FR-930 efficacy tracking to tune noisy triggers down |
| Missed CRITICAL alert (silent failure) | At-least-once delivery with idempotency keys, per-channel independence, 3× retry → dead-letter + admin alarm, and a delivery-status audit trail per notification |
| Unadjusted corporate actions producing false signals | CA table with adjustment factors applied to history; both raw and adjusted series stored; nightly reconciliation |
| Recommending an unfillable stock (circuit / ASM / GSM / F&O ban) | Daily surveillance ingest wired as a hard veto with a user-visible reason |
| **Research agent hallucinating** on open-ended web content | Mandatory citations — uncited claims are stripped before storage (FR-317); source allow-list + trust tiering; quality score that down-weights thin dossiers; the dossier is *context*, never a number source |
| Stale dossier driving a current decision | 30-day TTL + trigger-based regeneration on results/material events; `generated_at` shown in the UI; expired dossiers get zero weight |
| Deep research blowing the cost budget | Per-dossier caps on tool calls, tokens and wall-clock (FR-321); cached 30 days; runs only on triggers or Top-10/portfolio symbols, never on all 500 |
| Agents becoming a correlated echo of each other | Per-agent MCP tool permissions (§5.3.1) enforce independence; dispersion is measured and penalised, not averaged away |
| Scope creep toward auto-execution | Read-only broker scope, no order endpoint in the codebase, enforced by a CI architectural test |

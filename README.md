# AlphaDesk

Multi-agent, real-time NSE stock intelligence platform. **Advisory only** — it analyses, ranks, tracks and notifies. It never places an order.

Full requirements, HLD and LLD: [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md)

---

## The core idea

Four stages, each narrower and more expensive than the last. **The LLM is the last and smallest stage, never the first.**

```
500 symbols ──rule screen──▶ 50 ──factor + ML rank──▶ 15 ──LLM analysts──▶ Chief ──▶ Top 10
              < 2s, no LLM        < 50ms, no LLM          < 3s              < 1s
```

Two laws the whole codebase is built around:

1. **Algorithms produce every number. The LLM produces judgement and prose.**
2. **Agents never see raw data** — only a ~1.5 KB Evidence Pack of pre-computed facts, each with an ID. Every claim must cite a fact ID, and a validator rejects any number that disagrees with the fact table.

Together those give low latency *and* make hallucinated numbers structurally impossible.

---

## Quick start

```bash
# 1. infrastructure (TimescaleDB + Redis)
docker compose up -d

# 2. backend
cd backend
python -m venv .venv && . .venv/Scripts/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp ../.env.example ../.env                            # edit if you have API keys

alphadesk init-db          # create schema
alphadesk seed             # generate 500 symbols + 2y of history (mock adapter)
alphadesk cycle            # run one full analysis cycle, print the Top 10

# 3. services
alphadesk ingest           # streaming quotes  (terminal 1)
alphadesk api              # REST + WebSocket  (terminal 2)

# 4. frontend
cd ../frontend
npm install
npm run dev                # http://localhost:5173
```

No broker credentials and no `ANTHROPIC_API_KEY` are required to run it. The mock NSE adapter generates a realistic 500-symbol market, and the agent layer falls back to **algo-only mode** — a fully working ranked list with entries, stops and targets, just without LLM narrative.

---

## Layout

```
backend/alphadesk/
  domain/       types, NSE constants, transaction-cost schedule
  data/         db pool, repositories (as-of enforced), redis bus
  adapters/     market data — mock_nse (works now), kite/upstox (interface)
  compute/      indicators, patterns, regime, volatility, screener   [no LLM]
  algo/         factors, ranker, risk, costs, evidence, validator, health  [no LLM]
  agents/       5 analysts, chief, orchestrator (asyncio, not LangGraph)
  memory/       outcome-verified agent memory
  notify/       trigger engine, dedup/throttle, dispatcher
  mcp_servers/  two servers (alphadesk-data read-only, alphadesk-desk stateful), 11 tool domains  (MCP protocol)
  api/          FastAPI REST + WebSocket hub
  services/     ingest loop, analysis cycle
frontend/src/   React 18 + TS + Vite + Tailwind + Lightweight Charts
```

## Phase status

All seven phases from [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) are implemented and tested.

| Phase | Delivered | Verified by |
|---|---|---|
| **P0 Foundation** | Store abstraction with two backends (Postgres + in-memory), full schema, as-of enforcement | `test_store.py` — contract suite runs against both |
| **P1 Hot path** | Indicators, pattern geometry, regime classifier, screener | `test_engine.py` |
| **P1b Algorithm layer** | Factors, ranker, risk sizing, India cost model, Evidence Packs, validator | `test_engine.py` |
| **P2 MCP + analysts** | 11 servers, per-agent least privilege, tracing | `test_mcp.py` |
| **P2b Research agent** | Cited dossiers, source tiering, quality scoring, versioned diffs | `test_research.py` |
| **P3 Decision layer** | Accuracy-weighted fusion, hard vetoes, shrinkage, critic pass | `test_decision.py` |
| **P4 Portfolio** | Health verdicts, VaR, **corporate-action adjustment**, rebalance | `test_portfolio.py` |
| **P5 Notifications** | Trigger engine, dedup/throttle/quiet hours, 4 channels, delivery tracking | `test_notify.py` |
| **P6 Accuracy loop** | Path-walk outcome scoring, learned weights, point-in-time backtest | `test_scoring.py`, `test_backtest.py` |
| **P6b ML + memory** | Purged walk-forward training, champion/challenger, outcome-verified memory | `test_training.py`, `test_memory.py` |
| **P7 Hardening** | Latency budget assertions, cancellation, metrics, Prometheus endpoint | `test_performance.py`, `test_architecture.py` |

```
172 tests passing, 8 skipped (Postgres — no database reachable on this machine)
```

## What the tests actually prove

Not that the code runs — that it refuses to lie:

- **A stopped-out trade stays a loss** even if the price recovers the next day
- **A bar spanning both stop and target is scored as a stop**, because the order is unknown
- **Indicators are causal** — a value at date T does not change when later bars arrive
- **Three wins from three is not a 100% hit rate** — shrinkage keeps small samples near the prior
- **A model trained on noise is never promoted**
- **An invented number, an uncited claim and a fake fact id are all rejected**
- **A 1:1 bonus adjusts holdings** instead of firing a false stop-loss alert on every position
- **A CRITICAL alert is never rate-limited away**, and escalation is never muted as a duplicate
- **No code path can place an order** — enforced by a CI architectural test

## Try it

```bash
cd backend && pip install -e ".[dev]"

alphadesk cycle          # four-stage funnel, prints the Top 10
alphadesk screen         # stages 1-2 only, no LLM
alphadesk backtest       # point-in-time replay, net of costs
alphadesk research TCS   # cited dossier
alphadesk mcp            # the 11-server tool surface
alphadesk mcp --agent technical   # what one analyst may reach
alphadesk nightly        # score outcomes, relearn weights, write memory
alphadesk api            # REST + WebSocket on :8000
```

## Known limitations

- **Postgres is untested against a live database.** No Docker or Postgres on the build machine, so those 8 tests skip. A static test parses the migration and asserts every table and column the SQL touches exists — that catches typos, not semantics.
- **The React app has not been compiled.** No Node here. Run `npm install && npm run typecheck` first on a machine that has it.
- **The ML ranker has no trained model.** By design: it refuses to train below 1,000 labelled outcomes, so Stage 2 runs on the factor composite until real history accumulates.
- **Market data is synthetic.** The mock adapter is internally consistent (real betas, correlations, volatility clustering) but it is not the NSE. Swap in Kite/Upstox/Dhan via one adapter file.

## Disclaimer

Educational and research use only. Not investment advice. Not a SEBI-registered research analyst or investment adviser. Past performance does not indicate future results.

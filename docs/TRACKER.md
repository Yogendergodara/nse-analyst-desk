# AlphaDesk — Work Tracker

Companion to [`GAPS.md`](GAPS.md). Started 2026-09-29. Status: `TODO`, `IN-PROGRESS`,
`DONE-VERIFIED`, `BLOCKED`, `WONT-DO`. `STALE` in Notes = the register was wrong
about it; verified against the code, not redone.

"Caller/wiring proof" names the production caller. "DONE-VERIFIED" means a test
exercises the path through that caller, not just the module.

## A. Wiring gaps

| ID | Item | Priority | Status | Caller/wiring proof | Test | Notes |
|---|---|---|---|---|---|---|
| A1 | B-3/B-4 partial fills + liquidity into backtest | HIGH | DONE-VERIFIED | `services/backtest.py::Backtester.run` calls `simulate_partial_fill` on the entry bar; `_pick_at` now carries `suggested_qty` | `test_backtest.py`: partial cap, zero-liquidity refusal, ample-liquidity null | Slice done: order filled in the FIRST forward bar only at 5% participation (conservative; real desks work it over bars). Zero fill = counted in `unfilled`, not a trade. **Not done:** returns stay per-share % (not qty-weighted), so a partial fill is flagged, not size-weighted. |
| A2 | AG-2 agent-contract schema migration | MED | DONE-VERIFIED | `services/replay.py::_replay_one` calls `migrate_agent_output` on any stored decision not at `CURRENT_SCHEMA_VERSION`; reached via `GET /api/decisions/{symbol}/replay` | `test_decision_replay.py`: v1 migrated (legacy points stay uncited), unknown version → `cannot_replay` | Shares the audit-trail slice with A3/A4. **Not done:** only one migration path (1.0→2.0) exists; no stored v1 rows exist in reality, so this is exercised by a hand-built row. |
| A3 | AG-3 prompt versioning/registry | MED | DONE-VERIFIED | `contracts.register_prompt` called at import by `agents/prompts.py` (5 analysts + chief), `critic.py`, `research.py`; `build_audit` records the active version per LLM decision | `test_decision_replay.py`: all 8 prompts registered, edit changes fingerprint, rollback restores, re-register is a no-op | Version = content checksum, so nothing to remember to bump. **Not done:** rollback is available in code but no endpoint/CLI exposes it; `PROMPTS.fingerprint()` is returned by the replay endpoint but not stored per run. |
| A4 | AG-6 deterministic replay of a decision | HIGH | DONE-VERIFIED | `cycle.run_cycle` → `replay.build_audit` → `CycleResult.decision_audit` → `Store.save_run` (both backends) → `replay.replay_symbol` → `api/decision_routes.py` (auth required) | `test_decision_replay.py` (11); `test_store.py` round-trip on memory AND real Postgres 18 (opt-in: `ALPHADESK_TEST_POSTGRES=1 DATABASE_URL=...`) | Migration 006 adds evidence_hash/prompt_version/prompt_checksum. Replays: evidence integrity (hash), algorithmic score re-derived from stored pack, prompt identity. **Not replayed:** LLM stance/prose (non-deterministic; stated in the response's `scope_note`). Stores the full pack per decision (~50 rows/run). Postgres verified on a scratch cluster WITHOUT TimescaleDB/pgvector. Found: `Store.save_run` is not idempotent for recommendations (`uq_reco_run_symbol`) - pre-existing, untouched. |
| A5 | AG-11 research dossier into the cycle | MED | DONE-VERIFIED | `api/app.py` (both `run_cycle` calls) → `run_cycle(dossiers=)` → `_research_facts` → `evidence.build(dossier_facts=)` for the fundamental and news analysts | `test_dossier_in_cycle.py` (8): reaches the two analysts, not the others, uncited dropped, stale/too-old refused with a reason on `agent_stats`, other symbol's evidence hash unchanged (null), no dossiers = old behaviour | **Limit, stated plainly:** dossier facts are prose for LLM analysts; the score is arithmetic, so with the LLM off/failing (as in this environment: an invalid Mistral key) a dossier changes NO recommendation. **Not done:** dossiers still live in in-process `STATE` (lost on restart; CLI path passes none); the `research_dossiers` table has no writer. |
| A6 | N-3 channel registration | HIGH | DONE-VERIFIED | `api/app.py:118-149` registers InApp/WebPush/Email/Telegram at startup | `test_channel_registration.py`: configured → registered; unconfigured → absent | **STALE** in the register ("only InApp wired" was false). Only a guard test was missing; it passed immediately, as expected for a guard. |
| A7 | sue/drift `0.0` vs `None` | MED | DONE-VERIFIED | `cycle.py` → `standardised_unexpected_earnings` → `factors.forensic_screen` → `run_forensics` → `earnings_drift_signal` → `evidence.build` | `test_forensics.py`: too-little-history refusal, measured-zero null, missing actual/expected, unassessed≠no-drift, evidence pack omits unmeasured SUE | SUE is `None` when unmeasurable; `EarningsDrift.direction='unassessed'`, `strength=None`. Two old tests asserted `== 0.0` and were rewritten (they encoded the bug). **Not done:** no frontend consumer exists, so no UI change. |
| A8 | DB-13a set `alphadesk.user_id` GUC per request | MED | TODO | | | Nothing calls `set_config` (grep-verified) |
| A9 | DB-13b `FORCE ROW LEVEL SECURITY` | MED | TODO | | | Needs new migration 006; Postgres unavailable → cannot verify behaviourally |
| A10 | `MLRanker.predict` fabricated `0.0` for unmeasured inputs | MED | DONE-VERIFIED | `ranker.rank` → `MLRanker.predict` (medians persisted in `champion.json` by `RankerTrainer._maybe_promote`) | `test_ranker_model_wiring.py`: no-factors → refuses, imputes training median not 0, no-medians → refuses | `_features` emits `None` for vix/breadth/days_to_results/sentiment/factor sleeves; >34% unmeasured → None (policy bound, not fitted). 3 older serving tests passed no factors and were given real ones. Old champions without medians refuse any row with a gap. **Not done:** vix/breadth/days_to_results are still never supplied at serving, so they are always imputed - see C7. |
| A11 | B-1 entry slippage / no-chase rule (`entry_fill`) | MED | TODO | | | Found 2026-09-29: `entry_fill` has test-only callers, GAPS §9.1 calls B-1 'DONE and wired' but only the exit half is. Backtest enters at decision-day close. Wiring changes backtest numbers and the entry==last-close test, so kept separate |

## B. Correctness and honesty

| ID | Item | Priority | Status | Caller/wiring proof | Test | Notes |
|---|---|---|---|---|---|---|
| B1 | R-1 action definitions | MED | STALE | `publication.ACTION_DEFINITIONS`; `cycle.py:482` | `test_publication.py` | Exists and wired; verify definitions reach API/UI |
| B2 | R-2 min-confidence gate | MED | STALE | `cycle.py:482` `decide_publication` | `test_publication.py` | Wired |
| B3 | R-3/R-4 stale-data / completeness | MED | STALE | `cycle.py:465` `assess_readiness` | `test_publication.py` | Wired |
| B4 | R-5 explicit "data unavailable" state | HIGH | TODO | `Action.INSUFFICIENT_DATA` exists | | Check it survives to API and UI as its own state, not a WATCH |
| B5 | R-6 market-closed semantics | MED | TODO | | | Verify |
| B6 | R-7 dossier-vs-horizon freshness | MED | DONE-VERIFIED | `cycle._research_facts` calls `publication.dossier_freshness_conflict(horizon, age)` | `test_dossier_in_cycle.py::test_a_dossier_too_old_for_the_horizon...` | Refuses to use a too-old dossier and reports why. **Not done:** it does not veto/annotate the *recommendation* itself, only the evidence; the horizon limits (7/45/120 days) are the module's defaults, not tuned. |
| B7 | M-2 overlapping labels | HIGH | TODO | | | `mlops.deduplicate_overlapping` has zero callers |
| B8 | M-7 production-vs-backtest parity test | HIGH | TODO | | | |
| B9 | M-8 feature-leakage suite | HIGH | TODO | | | |
| B10 | N-12 persistent EscalationLog | MED | TODO | | | In-memory only; needs migration 006/007 |

## C. Product features

| ID | Item | Priority | Status | Caller/wiring proof | Test | Notes |
|---|---|---|---|---|---|---|
| C1 | 8.3 drift → automatic retrain | HIGH | TODO | | | `detect_drift`, PSI, `audit_dataset`, `class_weights` all unwired |
| C2 | 8.4 cold-start ladder | MED | TODO | | | `Stage`/`MLOpsLoop` exist, loaded by `MLRanker.load`; promotion path to verify |
| C3 | F-2 Risk Center page | HIGH | TODO | | | |
| C4 | F-3 notification-preferences UI | HIGH | TODO | | | |
| C5 | F-5 error/loading/empty/offline/stale states | MED | TODO | | | |
| C6 | F-6 auth-expiry UX | MED | TODO | | | |
| C7 | Training rows have no production writer | HIGH | TODO | | | Found 2026-09-29: nothing in `services/`, `cli_extra.py` or the store writes a `features` dict onto an outcome (grep-verified). The trainer can only be fed synthetic rows in tests. Prerequisite for C1 (a retrain trigger needs something to retrain on) |

## D. Hardening

| ID | Item | Priority | Status | Caller/wiring proof | Test | Notes |
|---|---|---|---|---|---|---|
| D1 | Security headers | HIGH | STALE | `app.py:245-253` middleware | `test_api_auth.py` | Register §4.2 says absent; present |
| D2 | Password policy | HIGH | STALE | `auth.check_password_policy`, `register` route | `test_auth.py` | Present |
| D3 | Refresh-token rotation + reuse detection | HIGH | STALE | `auth_routes.py:106` | `test_auth.py:223,400` | Present |
| D4 | JWT key rotation | MED | STALE | `KeyRing.rotate` | `test_auth.py:140` | Present |
| D5 | CSRF | LOW | WONT-DO | | | Bearer-header auth, no cookies (grep-verified); CSRF does not apply. Revisit if cookies are ever introduced |
| D6 | MFA | MED | TODO | | | Genuine gap; larger feature |
| D7 | T-3 API status-code/error/pagination tests | MED | TODO | | | |
| D8 | T-5 load tests (5k symbols / 10k clients) | LOW | TODO | | | May be BLOCKED on infra; smallest slice only |
| D9 | T-6 chaos tests (vendor/DB/Redis loss) | MED | TODO | | | |

## E. Not code — for the owner

| ID | Item | Status | Why |
|---|---|---|---|
| E1 | Compliance L-1 … L-9 | BLOCKED | Legal/regulatory decisions (SEBI classification, ToS, privacy policy, jurisdiction) |
| E2 | Validation on real data | BLOCKED | Needs live data over time; the register's top gap |
| E3 | Scrip-master / venue-master feed (D-10…D-15) | BLOCKED | Needs a real feed; `set_tradability()` cannot be wired safely without it |
| E4 | Market-data licensing (L-9) | BLOCKED | Legal review of vendor terms |

## Other stale register lines (noted, not worked)

- §14 "this is not a git repository" — it is (2 commits).
- §13 test counts are as of 2026-09-08.

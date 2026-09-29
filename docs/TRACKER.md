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
| A2 | AG-2 agent-contract schema migration | MED | TODO | | | `migrate_agent_output` unwired |
| A3 | AG-3 prompt versioning/registry | MED | TODO | | | `PromptRegistry` unwired; AG-6 depends on it |
| A4 | AG-6 deterministic replay of a decision | HIGH | TODO | | | Depends on A3 + a consumer; may split |
| A5 | AG-11 research dossier into the cycle | MED | TODO | | | Cycle has zero references to "dossier"; may split, dossiers live in in-process STATE |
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
| B6 | R-7 dossier-vs-horizon freshness | MED | TODO | | | `dossier_freshness_conflict` has zero callers; blocked-ish on A5 |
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

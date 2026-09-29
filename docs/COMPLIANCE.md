# AlphaDesk — Compliance Register

| | |
|---|---|
| **Status** | **Scaffolding, not legal advice.** Every item marked ⚖️ needs a qualified Indian securities lawyer before any launch, paid or free. |
| **Jurisdiction** | India — SEBI, NSE, DPDP Act 2023 |
| **Covers** | GAPS L-1 … L-9 |

---

## 0. What is already enforced in code

These are not aspirations. Each is asserted by a test, and the build fails without it.

| Control | Where | Test |
|---|---|---|
| No order-placement path exists anywhere | architectural test scans every module | `test_architecture.py` |
| Broker access is read-only by scope and by shape | `adapters/base.py` protocol has no write method | `test_adapter_protocol_exposes_no_write_methods` |
| Disclaimer on every screen, API response and notification | `api/app.py`, `notify/dispatcher.py`, frontend footer | `test_disclaimer_is_present_in_the_api` |
| Every recommendation is immutably retained | DB trigger refuses UPDATE/DELETE | `002_constraints.sql`, `test_retention.py` |
| Recommendations survive every purge and every erasure request | retention policy marks them never-purgeable | `test_recommendations_survive_every_purge` |
| Security-relevant actions are audited append-only | `AuditTrail`, `audit_log` table | `test_retention.py` |
| Secrets and PII redacted from traces and logs | `tracing.redact` | `test_tracing.py` |
| Consent required before inferring user preferences | `ConsentRegistry` | `test_contracts.py` |

---

## L-1 ⚖️ Product classification

**The question that determines everything else:** is AlphaDesk *research*, *investment advice*, or neither?

| Reading | Regulation | What it would require |
|---|---|---|
| Research analyst | SEBI (Research Analysts) Regulations 2014 | RA registration, NISM certification, research policy, disclosure of interest, record retention |
| Investment adviser | SEBI (Investment Advisers) Regulations 2013 | IA registration, fee-only model, suitability assessment, risk profiling, fiduciary duty |
| Neither — an analytical tool | — | Clear positioning as software; no personalised recommendation; no fee for advice |

**Current position:** the product publishes a ranked list with entry, stop and target levels, and scores a user's own holdings. That is *closer to research than to a spreadsheet*, and personalising output to a user's portfolio moves it further still.

**Assessment required before launch.** The most likely safe harbour is to position strictly as an analytical tool: no personalised advice, no fee tied to recommendations, and prominent educational framing — which is what the code does today, but positioning is a legal determination and not an engineering one.

---

## L-2 ⚖️ Suitability

Not implemented, and deliberately so: suitability assessment is a marker of *advisory* activity, and building it would push the product across the line described in L-1.

| If classified as | Suitability obligation |
|---|---|
| Analytical tool | None. Must not personalise to risk profile |
| Investment adviser | Mandatory risk profiling, periodic review, documented rationale per client |

**Note the tension.** `risk_profile` and `capital` already exist on the user record and feed position sizing. That is arguably personalisation. Either remove it from the sizing path or accept the classification consequences — this needs a decision, not a default.

---

## L-3 Consent capture

**Implemented.** `ConsentRegistry` (AG-13) with three scopes: `none` (default), `explicit_only`, `behavioural`.

Nothing is inferred about a user until they choose a scope. The default is no consent, and withdrawal is immediate.

**Still needed:** DPDP Act 2023 requires notice at the point of collection stating purpose, retention and grievance contact. That notice text is a legal deliverable, not a code one.

---

## L-4 Record keeping

**Implemented.** `RETENTION_DAYS` in `data/retention.py` is the single source of truth.

| Record | Retention | Rationale |
|---|---|---|
| Recommendations | **Never purged** | The accuracy record |
| Recommendation outcomes | **Never purged** | The accuracy record |
| Analysis runs | **Never purged** | Reproducibility of a published call |
| Audit log | ~7 years | Aligns with SEBI's five-year floor, with headroom |
| Notifications | 1 year | |
| Position health | 180 days | |
| Delivery attempts | 90 days | |
| MCP traces | 30 days | |

If L-1 lands on "research analyst", SEBI requires research reports and their rationale to be retained **five years**. The never-purge policy already exceeds that.

---

## L-5 Recommendation audit trail

**Implemented.** Every published recommendation stores:

- the full input snapshot (evidence hash, AG-6)
- the prompt version and checksum that produced it (AG-3)
- the model and schema version
- per-analyst scores and fusion weights
- the veto or critic reason where one applied

A recommendation can be replayed from its stored inputs and the reason for any divergence identified (`replay_decision`). A DB trigger makes the row immutable — the system cannot quietly improve its own history.

---

## L-6 ⚖️ Privacy policy

**Partially implemented.** Mechanics exist; the published policy does not.

| DPDP requirement | Status |
|---|---|
| Right to access | ✅ `GET /api/auth/me/export` |
| Right to erasure | ✅ `DELETE /api/auth/me` + `RetentionService.erase_user` |
| Purpose limitation | ✅ consent scopes |
| Data minimisation | ✅ PII redacted from traces and logs |
| Breach notification | ❌ process, not code |
| Grievance officer | ❌ a named person is required |
| Published privacy notice | ❌ ⚖️ |

**The one design decision worth flagging to a lawyer:** erasure removes personal data but **retains anonymised recommendation outcomes**. The rationale is that a deletion request must not become a way to erase evidence of how the system performed. That balance is defensible but is a legal judgement.

---

## L-7 ⚖️ Terms of service

Not written. Must cover at minimum:

- no guarantee of accuracy, availability or profit
- the user makes every investment decision; the platform executes nothing
- explicit disclaimer of liability for losses
- past performance does not indicate future results
- the platform may be wrong, and its own measured accuracy is published in-app
- acceptable use and rate limits
- account termination

---

## L-8 ⚖️ Jurisdiction

Indian law; Indian courts. If offered outside India, each additional jurisdiction brings its own regime (SEC/FINRA in the US, FCA in the UK) — none of which this design has been assessed against.

---

## L-9 ⚖️⚖️ Market data licensing — **the item most likely to invalidate the product**

> **Recorded 2026-09-29: two current data uses are for personal, non-commercial use only and must
> be replaced by licensed sources before ANY commercial launch, paid or free.**
>
> 1. **AMFI size bands.** `data/reference/amfi_size_bands.json` holds two numbers (the market cap
>    of AMFI's 100th and 250th ranked companies) and the list date. AMFI's Terms of Use
>    (https://www.amfiindia.com/terms-of-use; no effective date shown) grant a right to use the
>    site "for your personal and non-commercial use only" and say "You shall not store
>    electronically any significant portion of any part of the Site". The owner decided (2026-09-29)
>    on personal, non-commercial use, storing only those two values and the date (never the list),
>    with the list date shown in every answer that uses them. Before a commercial launch: obtain
>    AMFI's written permission, or classify from a licensed source.
> 2. **Yahoo Finance feed** (`adapters/yfinance_nse.py`): prices, fundamentals, news and company
>    descriptions come from an unofficial, unlicensed scrape. Yahoo's terms do not grant
>    commercial, redistribution or derived-data rights. This is the risk L-9 below describes, and
>    it applies to the whole product, not only to this item.
>
> Neither is a licence problem *today* only if the product remains a personal tool. That is a
> statement of the owner's intent, not legal advice. ⚖️

Everything else on this page is solvable with documents. This one can stop the product outright, and it is cheap to check early and expensive to discover late.

| Right | Question to the vendor | Consequence if absent |
|---|---|---|
| **Display** | May we show quotes to end users? | No live prices in the UI |
| **Redistribution** | May we send prices to a user's phone? | No price in a notification |
| **Storage** | May we retain history? | No backtesting |
| **Derived data** | Do indicators and scores computed from the feed belong to us? | **The entire product** |
| **Historical** | Is a separate licence needed for archives? | No backtesting |
| **Commercial use** | Is a paid product permitted? | No revenue model |
| **Attribution** | Must the source be displayed? | UI change |
| **Rate limits** | Contractual as well as technical? | Architecture change |

**Specifically to resolve before launch:**

1. **Exchange data.** NSE licenses real-time data. A broker API key for personal trading generally does **not** grant redistribution rights to your own users.
2. **Derived data.** A recommendation computed from licensed prices may be considered a derived work. This is the single most important question on the page.
3. **Bhavcopy.** Published EOD data is more permissive than the real-time feed — verify the terms rather than assuming.
4. **News and filings.** Exchange announcements differ from a commercial news feed; the latter almost never permits redistribution.

---

## Pre-launch checklist

Nothing ships to a second user until every line is answered.

- [ ] ⚖️ L-1 product classification determined in writing
- [ ] ⚖️ L-9 data licensing confirmed for **display, redistribution, storage, derived data**
- [ ] ⚖️ L-7 terms of service published
- [ ] ⚖️ L-6 privacy notice published, grievance officer named
- [ ] ⚖️ L-2 decision on whether risk-profile-based sizing is retained
- [ ] Breach notification process documented
- [ ] Disclaimer reviewed by counsel (present in code, wording unreviewed)
- [ ] Accuracy dashboard reviewed — publishing measured performance carries its own representations
- [ ] Confirmed: no fee is charged for advice under any reading of L-1

---

## Standing disclaimer

> AlphaDesk is an educational and research tool. It is not investment advice. It is
> not operated by a SEBI-registered Research Analyst or Investment Adviser. It
> places no orders and holds no funds. Past performance does not indicate future
> results. Every investment decision is the user's own.

This text appears on every screen, in every API response and on every outbound
notification — enforced by test, not by convention.

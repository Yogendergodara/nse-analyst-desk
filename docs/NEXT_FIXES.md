# Next fixes — filtered Top 10 and speed

| | |
|---|---|
| **Date** | 2026-09-29 |
| **Start when** | Every open item in `GAPS.md` / `TRACKER.md` is DONE-VERIFIED, BLOCKED or WONT-DO |
| **Status** | S-0 done 2026-09-29. Everything else not started. Line references re-verified 2026-09-29 (table below); the in-text numbers are the old ones and are corrected as each item is worked |
| **Rules** | `CLAUDE.md` applies in full: algorithms rank, the LLM writes prose; filter the real universe, never generate tickers; refuse rather than widen; below ~15 names there is no Top 10 |

---

## Line references, re-verified 2026-09-29

18 commits landed after this file was written. Where the doc says `X`, read `Y`:

| Doc says | Now | What it is |
|---|---|---|
| `cycle.py:227-228` | `cycle.py:278-279` | `screen_limit` / `rank_limit` |
| `cycle.py:545` / `:596` | `cycle.py:596` (+ `config.py:142`) | `max_per_sector` cap |
| `cycle.py:347` | `cycle.py:398` | `riskmod.diversify` |
| `cycle.py:279-295` | `cycle.py:330-345` | earnings fetched in a sync `for` loop |
| `cycle.py:404-410` | `cycle.py:457` | memory reads, one await per agent |
| `cycle.py:473-489` | `cycle.py:527` | critic loop |
| `cycle.py:549-551` | `cycle.py:550` | `len(picks) >= final_picks` |
| `cycle.py:585-594` | `cycle.py:585` (`if not gate.actionable`) | only BUY/ACCUMULATE survive |
| `cycle.py:386-394` | `cycle.py:439-441`, `cycle.py:99` (`_research_facts`) | dossier use (see F-7) |
| `api/app.py:731` | `api/app.py:775` | `GET /api/picks/top10` |
| `api/app.py:478`, `:621` | `api/app.py:504`, `:664` | `STATE["running"]` |
| `api/app.py:629` | `api/app.py:672` | themed `run_cycle` call |
| `api/app.py:636-639` | `api/app.py:679-682` | "deliberately not saved" comment |
| `api/app.py:543` | `api/app.py:586` (and `:840`) | 180-day history |
| `api/app.py:525-527` | `api/app.py:553-609` | `_query_metrics` and its never-expiring cache (`STATE["query_metrics"]`) |
| `themes.py:136-140` | `themes.py:138-139` | `midcap` / `mid cap` -> `"<="` (still true) |
| `yfinance_nse.py:359`, `:154` | unchanged | cache key, `yf.Ticker` per symbol |
| `analysts.py:209`, `chief.py:77-91`, `publication.py:175-176` | unchanged | abstain, confidence weight, `actionable` |

**F-7 status:** partly done by `010a72e`. `run_cycle(dossiers=)` now turns a cached,
fresh, cited dossier into facts for the fundamental and news analysts. Still true: the
cycle never *triggers* research, so with no cached dossier nothing changes. Also still
true, and now measured: the dossier only reaches LLM analysts, so with the LLM down a
dossier changes nothing.

---

## The problem in one example

A user asks for **chemical** stocks. Today they get 1–3 names. They expect the
best 10 out of *all* chemical stocks, ranked.

Why it happens today (traced, not guessed):

1. `/api/analysis/themed` does re-run the cycle over every chemical stock, but
   the funnel's stage limits shrink with the universe
   (`services/cycle.py:227-228`). About 11 chemical names give
   `screen_limit = 10` and `rank_limit = max(5, 10 // 3) = 5`. **Only 5 reach
   the analysts.**
2. The decision stage then applies `max_per_sector = 3` (`config.py:139`,
   `services/cycle.py:545`). Every stock in a chemical query is in the same
   sector, so **at most 3 can be picked.**
3. Correlation pruning (`riskmod.diversify`, `cycle.py:347`) removes more,
   because stocks in one sector are correlated by nature.

The universe itself has only ~11 chemical names (`adapters/universe.py`). That
is below the 15-name floor, so even after the fix, an honest answer is "all
11, ranked, not a Top 10", unless more *real, verified* chemical tickers are
added.

---

## Order

| # | ID | Item | Priority | Status |
|---|---|---|---|---|
| 1 | S-0 | Measure the baseline before changing anything | HIGH | **DONE 2026-09-29**, results in the S-0 section |
| 2 | P-9 | **Filtered Top 10: LLM → algorithm → LLM research, with backfill** | **HIGHEST** | TODO — needs the `CLAUDE.md` rule sign-off; everything below builds on it |
| 3 | P-2 | Sector query must rank the whole sector (funnel limits + sector cap) | HIGH | **DONE-VERIFIED 2026-11-25** for filtered queries; correlation pruning removed there rather than reported, still silent in the main cycle (TRACKER F-P2) |
| 4 | S-1 | Score once, serve filters from the stored run | HIGH | TODO |
| 5 | P-1 | Filtered Top 10 endpoint (sector, size, style, horizon) | HIGH | BUILT as `POST /api/picks/filtered`; one gap: the response does not say which run the scores came from (TRACKER F-P1, 2026-11-25) |
| 6 | P-4 | Real market-cap bands | HIGH | **BLOCKED 2026-09-29** - AMFI's Terms of Use forbid storing a significant portion of the list without written approval (see the P-4 section) |
| 7 | P-6 | Remove the global single-run lock for reads | HIGH | **DONE-VERIFIED 2026-11-25** (hermetic: two users at once during a running cycle, overlap proven; TRACKER F-P6) |
| 8 | S-2 … S-7 | The individual slow steps | MEDIUM | TODO |
| 9 | P-5 | "Starter" / beginner preset | MEDIUM | **DONE-VERIFIED 2026-11-25**: every safety check removes the name, Beneish added, red-flag test through the route (TRACKER F-P5) |
| 10 | P-7 | Small sectors: honest labelling + more real tickers | MEDIUM | TODO |
| 11 | P-8 | Filter controls on the Picks page | MEDIUM | PARTLY BUILT: sector/size controls, label, refusal state; no Style or Horizon picker, no eligible count on a Top 10, no "which run" (TRACKER F-P8, 2026-11-25) |
| 12 | P-10 | "Startup" = young company: listing route + founding year, quoted | MEDIUM | AGE RULE DONE 2026-10-13 (founding year by code, N = 20); listing route NOT built - no disclosure states it |

---

## Design problems

### P-1 · Everyone gets the same Top 10

**Where:** `GET /api/picks/top10` (`api/app.py:731`) returns
`STATE["last_cycle"]` with no parameters.

**Fix:** `GET /api/picks/top10?sector=&size=&style=&horizon=`. With no filters
it behaves exactly as today. With filters it ranks within the filtered set
(see S-1 for how, without re-running everything).

**Test:** *"A user asks for chemical stocks and gets chemical stocks ranked
among themselves, not the chemical names that happened to be in the global
Top 10."*

**Done when:** a filtered request returns names that are all in the filter, and
the response says which run the scores came from and how many names were
eligible.

### P-2 · A sector query can never produce more than 3 picks

**Where:** `services/cycle.py:227-228` (stage limits), `:545` (sector cap),
`:347` (correlation pruning).

**Fix:**
- When the request already pins one sector, skip `max_per_sector`. It exists
  to diversify a mixed list; on a single-sector list it only truncates.
- When the universe is small, don't shrink `rank_limit` below the number of
  names that can honestly be shown. The limits were written for the 500-name
  funnel.
- Keep the correlation pruning, but report what it removed and why, rather than
  silently dropping names.

**Test:** *"A pharma-only request with 20 eligible names is not capped at 3 by
a diversification rule meant for mixed lists."* Also the refusal test: *"with
8 eligible names the answer is 'too few to rank', not a Top 10."*

### P-3 · Mixing filtered and main runs

A themed result is deliberately not saved, tracked or broadcast
(`api/app.py:636-639`). **Keep that.** A user's filter must never enter the
desk's own accuracy record. Every change below must preserve it.

### P-4 · Size bands are not real ranges

**Where:** `services/themes.py:136-140`. `midcap` and `mid cap` map to `"<="`,
which reads as "market cap at most X", so a mid-cap query likely includes
small caps. **Verify with a test before changing it.**

**Fix:** use the published AMFI classification: large = top 100 by market
cap, mid = 101–250, small = 251+. It is a published rule, not a threshold
tuned to this data. Classify by rank against the full listed market, not
against our 154-name universe. If that ranking isn't available, say so and
don't invent bands.

**Test:** *"A mid-cap request contains no small caps and no large caps."* Plus
a published-constants test on the 100 / 250 boundaries.

**Blocked 2026-09-29 - terms of use.** AMFI's Terms of Use (https://www.amfiindia.com/terms-of-use, read 2026-09-29; no effective date is shown) say: "non-exclusive, personal, non-transferable, non-sublicensable, limited and revocable right to access, use and display this Site... for your personal and non-commercial use only"; "You may not publicly perform, publicly display, transmit, publish, participate in the sale or transfer of, modify, or create derivative works based on anything available through the Site"; and "You shall not store electronically any significant portion of any part of the Site." Storing the categorisation list as a reference file is that, so it was not stored and no bands were invented. Decision needed: written permission from AMFI, a differently licensed source, or personal non-commercial use only. Until then a size query returns an empty main list plus a labelled closest-matches section.

**Honesty note:** the current universe is mostly large and mid caps. A
small-cap request may correctly return "too few to rank".

### P-5 · No "starter" preset

**Needs a decision first:** what does "starter" mean? The assumption is a
beginner-safe list.

**Proposed definition (all measured, no LLM):** large or mid cap, below-median
volatility (GARCH forecast), liquid (Amihud illiquidity percentile), no
forensic flag (Beneish / Altman), not in a circuit band.

**Test:** *"A stock with an accounting red flag never appears in the starter
list, however high its momentum."*

### P-6 · One analysis at a time for the whole app

**Where:** `STATE["running"]` (`api/app.py:478`, `:621`). One user's filtered
search blocks every other user with a 409.

**Fix:** once S-1 lands, filtered reads don't run a cycle, so they need no
lock. Keep the lock only for the full cycle that writes the published run.

**Test:** *"Two users filtering at the same time both get answers; neither gets
'a cycle is already running'."*

### P-7 · Many sectors are too small to rank

About 11 chemical names, and other sectors are similar. The universe has 154
names (`adapters/universe.py::_CORE`).

**Fix:**
- Always return the eligible count and the label ("ranked within 11
  chemical stocks").
- Add real tickers to the universe: verified NSE listings only, each checked
  to return real history from the adapter. **Never let a model suggest
  tickers.**

**Test:** *"Below 15 eligible names the response is not labelled a Top 10."*

### P-8 · No filter controls in the UI

**Where:** `frontend/src/pages/Picks.tsx` has a free-text themed box only.

**Fix:** filter chips for Sector, Size (Large / Mid / Small), Style (Starter,
Growth, Value, Momentum) and Horizon. Show the eligible count, the "ranked
within N" label, and which run the scores came from. Show the refusal state
when there are too few names.

**Done when:** `make typecheck` passes and it has been checked in the running
app, not only compiled.

### P-9 · Filtered Top 10: LLM → algorithm → LLM research, with backfill

**What the user wants:** "Top 10 mid-tier", "top 10 chemical companies".
1. The LLM understands the request.
2. The algorithm finds and ranks the real candidates.
3. The LLM researches each one (web search, filings, news) and approves or
   rejects it.
4. A rejected stock is **replaced by the next one**, which is researched in
   turn, until there are 10.

The LLM **does** change the decision. It never leaves a short list because it
dropped names without replacing them.

#### What is wrong today (traced 2026-09-29)

```
universe → filter → screen (cap 50, or n/2)
         → algo rank (cap 15, or 5 on a small set) → correlation prune
         → 5 analysts per name → chief.fuse → conviction → action
         → LLM critic on the top 5: penalty / block
         → publication gate → keep ONLY BUY / ACCUMULATE
         → Top 10 = however many survived. No backfill
```

The problem is not that the LLM influences the result. It is that it
**removes names without replacing them**, through side doors, using numbers
nobody checks:

| # | Fault | Where | Effect |
|---|---|---|---|
| F-1 | LLM `abstain` removes an analyst. Fewer than 3 active → `WATCH`, conviction **0.0** | `agents/analysts.py:209`, `agents/chief.py:77-86` | A cautious model deletes a stock silently. `0.0` also breaks the `None ≠ 0.0` rule |
| F-2 | LLM self-reported `confidence` is a weight inside conviction | `agents/analysts.py:201`, `agents/chief.py:89-91` | An unmeasured model number reorders the list |
| F-3 | LLM critic adds penalty points and can block, with no citation required and no replacement | `services/cycle.py:524-540`, `agents/critic.py` | A demoted stock just disappears |
| F-4 | Validator-rejected claims may leave a verdict with nothing usable. **Verify** whether that becomes an abstain | `agents/analysts.py:213` → `algo/validator.py` | A hallucination check becomes a removal |
| F-5 | Only BUY / ACCUMULATE count as the Top 10 | `algo/publication.py:175-176`, `services/cycle.py:585-594` | In a weak market or sector the list is empty, although a ranking exists |
| F-6 | No backfill. Only the top 15 (or 5) are ever analysed | `services/cycle.py:227-228`, `:549-551` | The list is short because of a fixed cut |
| F-7 | Research dossiers exist (`POST /api/stocks/{symbol}/research`) but only influence the cycle if one happens to be cached in `STATE["dossiers"]`. Research is never triggered by the cycle itself | `api/app.py:491`, `services/cycle.py:386-394` | The strongest LLM capability (web research) is not part of how picks are chosen |

#### Is the requested flow the right one? Yes, with six changes

The request (LLM → algorithm → LLM research, with backfill) is the right shape.
The LLM is used for what it is good at (understanding language, reading
documents), and the algorithm for what it is good at (consistent, auditable
numbers). These six changes make it give the best result, not just a full list:

| # | Change | Why |
|---|---|---|
| 1 | **Stage 1 outputs filters, never tickers.** The LLM turns "chemical mid-tier" into `{industry: chemicals, size: mid}`. The filter runs on the real universe | A model asked for stocks invents plausible, non-existent or delisted tickers (`CLAUDE.md`). A filter cannot |
| 2 | **Company tags are built once, offline, not per request.** The LLM reads each company's business description and tags its industries ("specialty chemicals", "agrochemicals"), with the source quoted. Tags are stored and reviewable | Sector labels are too coarse: many chemical makers sit under "Materials". Doing it per request would be slow and give different answers each time |
| 3 | **A rejection must cite evidence.** Reject = a specific, cited red flag (governance, fraud, litigation, a filing, "not actually a chemical company"). A rejection with no valid citation is thrown out by the validator and the stock stays | Otherwise a cautious or confused model rejects good stocks, and backfill replaces the best names with worse ones |
| 4 | **Three outcomes, not two: approve, flag, reject.** A flag is a real concern that is shown on the row, and the stock stays in | Most concerns are "worth knowing", not "exclude". Two outcomes push everything to reject |
| 5 | **The list keeps algo order and shows an action label per row.** The Top 10 is the 10 highest-ranked names that passed research, each labelled BUY / ACCUMULATE / WATCH / AVOID, plus a count "3 of these 10 are buyable now" | This fixes F-5. "Best 10 mid caps" and "what to buy today" are different questions, and both answers are useful |
| 6 | **Measure whether research helps.** Every approve/flag/reject is stored. Once the horizon passes, compare the forward returns of rejected vs approved names, and the algo-only list vs the researched list | Without this, nobody knows whether the research stage improves results or just adds noise and cost. "Best result" is a claim that needs a number |

#### New flow

```
USER: "top 10 chemical mid-tier companies"
  │
  ▼
STAGE 1 · LLM: understand the request
  → structured filters: {industry: chemicals, size: mid, style: -, horizon: swing}
  → shown to the user: "Read as: Chemicals · Mid cap"   (one click to correct)
  → LLM down → the existing keyword parser (services/themes.py) as fallback
  ▼
STAGE 2 · ALGORITHM: find and rank
  filter the REAL universe with the stored company tags + AMFI size bands (P-4)
  → eligible < 15 → "too few to rank: N names" (still researched and listed, not called Top 10)
  → hard data rules only (history length, tradable, not suspended)
  → algo rank ALL eligible names → a queue in rank order
  ▼
STAGE 3 · LLM: research, with backfill
  take the next batch from the queue (slots left + 2 spare), research IN PARALLEL:
     web search + filings + news + the algo's own facts  (dossier, cached 24 h)
     the LLM must address the algo's reasons, not ignore them
     → APPROVE | FLAG (cited concern) | REJECT (cited red flag)
     → the validator throws out any reject without a valid citation → becomes FLAG
  rejected → the next name from the queue is researched
  repeat until 10 passed OR the queue is empty OR the budget is used up
  ▼
STAGE 4 · ALGORITHM: label and assemble
  the Top 10 = passed names in algo rank order (research decides IN or OUT, never the order)
  per row: action label from deterministic gates (vetoes, risk-reward, conviction, data readiness)
  ▼
RESPONSE
  rows:  rank · symbol · action label · reason · research verdict + citations · flags
  meta:  "Read as: Chemicals · Mid cap" · eligible 11 · researched 11 · passed 7 · buyable now 3
         rejected names listed with the reason (not hidden)
  ▼
STAGE 5 · MEASURE (later, from stored verdicts)
  did rejected names do worse than approved ones? does the researched list beat algo-only?
```

#### Limits (settings, not magic numbers in code)

| Setting | Proposed default | Why |
|---|---|---|
| `picks_target` | 10 | |
| `research_batch_spare` | 2 | Research 12 at once, not 10: some will be rejected, and one parallel batch is faster than two |
| `research_max_candidates` | 30 | Stops a weak sector from researching the whole universe |
| `research_time_budget_s` | 90 | After this, return what passed so far, say so, and finish in the background (push via the existing `research.ready` WebSocket event) |
| `research_cache_ttl_h` | 24 | Invalidated early by a new filing or material news. A repeat request makes zero new web calls |
| `research_concurrency` | 6 | Web search and LLM rate limits |

If the queue runs out: return "7 passed out of 11 researched", with the 4
rejections and their reasons. **Never lower the bar to reach 10.**

#### Rule: every query always gets a result, and it matches the query

The user must never see an empty page or a bare "cannot rank". Every request
returns something useful, and every name shown matches what was asked, or is
clearly marked as not matching.

| Situation | What the user gets |
|---|---|
| ≥15 eligible, 10 pass research | **Top 10**, as above |
| ≥15 eligible, fewer than 10 pass | The ones that passed, ranked, **then** the rejected ones below with their cited reasons. Never padded with non-matching names |
| Fewer than 15 eligible (e.g. 11 chemical) | **All of them, researched and in algo order**, labelled "ranked within 11 chemical companies". A small list is still shown; it is only not *called* a Top 10 |
| The filters match nothing (e.g. "small-cap chemical" with 0 names) | The **closest real matches** in a **separate, labelled section**: "No small-cap chemical companies in our coverage. Closest: mid-cap chemical (4), small-cap specialty materials (3)", with **which filter emptied the list** |
| LLM down | Still a ranked list: keyword parser for stage 1, algo order, "research unavailable" on every row |
| Research budget used up | What passed so far now, the rest delivered via the `research.ready` WebSocket event, with "3 still being researched" shown |

**"According to the user's query"** means:
- Stage 1's reading of the query is shown ("Read as: Chemicals · Mid cap")
  and can be corrected in one click. If the reading is wrong, everything after
  it is wrong.
- Every row in the main list satisfies every filter. Research also checks it
  ("is this actually a chemical company?"). A mismatch is a cited reject, not
  a silent keep.
- The query's style and horizon (starter, growth, swing, long-term) change the
  ranking factors and the research questions, not only the filter.

**Why the closest matches are a separate section:** `CLAUDE.md` forbids
silently widening a query and calling it a result. A labelled "closest
matches" section, with the reason the exact query came back empty, gives
the user a result **and** keeps it honest. Mixing the two would not.

**Test:** *"No request returns an empty response. A query matching nothing
returns labelled closest matches and names the filter that emptied it; no
non-matching name ever appears in the main list."*

#### What the LLM may and may not do

| May | May not |
|---|---|
| Turn the request into filters | Name tickers |
| Tag companies' industries, with the source quoted | Add a company that isn't in the universe |
| Approve, flag or reject a candidate, with citations | Reject without a valid citation |
| Write the thesis, bull/bear case and risks | Produce a score, a conviction, a target price or the order |

**Code changes this implies:** remove LLM `confidence` from the fusion weights
(F-2). An abstain means "no prose", not "no analyst" (F-1). The critic is folded
into the stage-3 research verdict and gets the same citation rule (F-3). The
cycle triggers research itself instead of relying on a cached dossier (F-7).
Conviction that can't be computed is `None`, never `0.0`.

**This needs a sign-off:** `CLAUDE.md` says "no model … orders a list". A
research reject removes a name from the list, so the rule should be
updated deliberately, not bent quietly. Proposed wording:

> *The LLM may approve, flag or reject a candidate the algorithm ranked, with
> cited evidence, and a rejected candidate is replaced by the next one. It
> never produces a score, the order of the list, or a ticker.*

#### Tests (behaviour, named failures)

- *"Asking for chemical companies returns only companies in the real universe,
  even if the LLM's filter step suggests a ticker."* (never generate)
- *"A rejected stock is replaced by the next-ranked one, and the list reaches
  10 when enough candidates exist."* This is the headline test.
- *"A rejection with no valid citation does not remove the stock; it becomes a
  flag."*
- *"A rejection that disputes a fact the code already checked (listing date, founding
  year, age at listing, sector, size band, ownership) does not remove the stock; it
  becomes a flag and the claim is shown as overruled."* Added 2026-10-14 after the
  first real startup run, where 4 of 5 cited rejects disputed the listing date or
  re-applied the age rule (TRACKER H15). Research decides only what code cannot
  check: a demerger, a different business, governance.
- *"With the LLM down, the request still returns a ranked list from the keyword
  parser and algo order, labelled 'research unavailable'."*
- *"When the queue runs out, the answer says '7 passed of 11' and lists the
  rejections. It does not relax a filter or a gate."* (refuse rather than widen)
- *"The order of the Top 10 is the algo rank order, whatever the research
  verdicts say."*
- *"A repeat request within the cache window makes zero new web or LLM calls."*
- *"Changing the LLM's self-reported confidence does not change any conviction."*
- *"With 12 eligible names, the answer is not labelled a Top 10."*
- *"A forensic-veto stock still shows as AVOID with its reason, even if the
  research approves it."* Deterministic safety vetoes stay above the LLM.

#### Done when

- "Top 10 mid-tier" and "top 10 chemical" return 10 researched names whenever
  enough real candidates exist, and an honest "N passed of M" when they don't.
- Every rejection and flag shows its citation. Every row shows its action label.
- A repeat request is served from the cache.
- Research verdicts are stored and the stage-5 comparison has a report (even if
  it has too few outcomes to say anything yet, and says so).
- The `CLAUDE.md` rule is updated after sign-off, and `ALGORITHMS.md` /
  `PROJECT_SPEC.md` describe the new flow.

### P-10 · "Startup" means a young company, not a recent ticker (planned 2026-10-05)

**Today.** `preset.startup` passes anything Yahoo first priced within 5 years.
On the real universe that includes demergers of old businesses (TMCV, VAML,
ENRIN, JIOFIN) and IPOs of mature companies (HYUNDAI, LGEINDIA, ...). Nothing
in any configured feed says how a company listed or when it was founded, and a
hand-typed list of demergers would be facts from memory. So until the fields
below exist, the preset says what it does: Read as "Recently listed, including
demergers and IPOs of established companies (last 5 years)".

**Fields: two facts per company, each kept only with a verbatim quote.** Same
rules as industry tags (`data/company_tags.py`): read once from the company's
own disclosure, stored, reviewable. A query is a lookup and never a model call.

| Field | Values | Accepted only if |
|---|---|---|
| `listing_route` | `ipo` · `demerger` · `migration` (SME board, or another exchange) · `unknown` | the quote is in the source text **and** contains a word for that route (`ipo`: "initial public offer"/"IPO"; `demerger`: "demerger"/"scheme of arrangement"/"demerged"; `migration`: "migrated"/"SME platform"). Otherwise `unknown`. |
| `founded_year` | a year, or `None` | the year appears **as a four-digit token inside the quote** ("incorporated on ... 2010"), lies between 1850 and the listing year, and the quote has "incorporated", "founded", "established" or "commenced operations". A year the model writes and the quote does not hold is rejected. |

Both are tagging (a fact copied from the disclosure, checked by code against
the quote), not a model producing a number: the year is accepted only if it is
in the quote. Source order: the business summary we already fetch, then the
offer document or scheme of arrangement if a fetch path is approved.

**Schema.** `db/migrations/013_company_listing_facts.sql`, idempotent:
`ALTER TABLE company_tags ADD COLUMN IF NOT EXISTS` `listing_route TEXT`,
`listing_route_quote TEXT`, `founded_year INT`, `founded_year_quote TEXT`,
`facts_source TEXT`, `facts_tagged_at TIMESTAMPTZ`, then the
`schema_migrations` insert. `CompanyTag` gains the same optional fields;
`CompanyTags` (in-process store) mirrors them.

**Eligibility once tagged** (`algo/new_listing.py`, arithmetic only):
1. listed within 5 years (unchanged, from the adapter's date);
2. `listing_route == "ipo"` (a demerger or migration is excluded, with that reason);
3. company age at listing = listing year − `founded_year` ≤ **20 years** (owner's decision,
   2026-10-05; a declared constant, `MAX_COMPANY_AGE_AT_LISTING = 20`, not fitted).

A missing or `unknown` fact is "could not check": the name goes to the labelled
"could not check" section (as R-1 does for unmeasured values), never into the
main list and never silently passed. Read as switches to "Young companies listed
in the last 5 years (IPO, founded within 20 years of listing)" **only** when every name in the
answer was checked; otherwise it keeps the current wording and states the
unchecked count.

**Tests to write with it** (behaviour, named failures):
- a demerger is never a startup (TMCV-like fixture, quoted "scheme of arrangement");
- an IPO of a company founded 20 years before listing passes and 21 years before is excluded, with
  the reason (the boundary is inclusive, like the 5-year listing rule);
- an IPO of a company founded 1996 that listed in 2024 is excluded, with the reason;
- an untagged recent listing is "could not check", not a pass;
- a founded year that is not in the quote is rejected and the field stays `None`;
- `listing_route` without a route word in the quote is `unknown`.

**Built 2026-10-13, with two deviations.** (1) `listing_route` is not built: none of the 187 business summaries says how the company listed, so the field would be unknown for every name and, as designed here, would empty the preset. The age rule stands alone and the label says the route is not checked; a demerger of an old business incorporated recently (VAML, 2023) still passes it and only research catches it. (2) `founded_year` is read by code, not a model: Yahoo's summaries end "<Name> was founded in YYYY and is based in ..." (187 of 187), so a regular expression gives the same answer every time and the sentence is the quote. The year floor is 1600, not 1850 (SBIN is 1806). Facts live in a `company_facts` table (migration 013). See TRACKER F-P10.

**Was blocked on:** a working model key (G9: the tagger needs one). Checked 2026-10-05: every real
run reported research unavailable and the reader fell back to keywords. Until it works, the honest
Read as label above stays exactly as it is.

---

## Speed problems

### S-0 · Measure first — DONE 2026-09-29

`stage_timings_ms` already exists (`Stopwatch`, `sw.lap` in `cycle.py`).

**Fix:** record a baseline for the main cycle, the themed cycle and the first
query after a restart. Record it on both the mock and the yfinance adapter,
and write the numbers into this file. Every speed fix below reports its
before/after against this baseline. No claim of "faster" without a number.

#### S-0 results

Produced by `backend/scripts/baseline_timings.py <adapter>`, one fresh process per
adapter (so "first query" is genuinely cold). **LLM off** (`LLM_PROVIDER=none`): these
are the deterministic funnel only. The configured key currently returns 401, so a
with-LLM baseline could not be taken; it would add the analysts and critic on top and
must be measured separately, labelled as such. Dated 2026-09-29, one machine.

| | mock (502 names) | yfinance (154 names) |
|---|---|---|
| First themed query after restart (`_query_metrics`) | 0.91 - 0.98 s | **21.4 s** |
| Second query (cached) | 0 ms | 0 ms |
| Themed cycle ("chemical") | 2.0 - 2.1 s (33 eligible) | 7.6 s (10 eligible) |
| Main cycle | 4.15 - 4.17 s | **51.3 s** |
| Main cycle: `market_state` | 3.36 s | 6.7 s |
| Main cycle: `stage2_rank` | 0.30 s | **42.3 s** |
| Main cycle: other stages | < 0.3 s each | < 1.4 s each |
| Picks returned (main / themed) | 10 / 2 | **0 / 0** |

Mock: three runs, spread about 5%. yfinance: one run (about 4 minutes of real network calls
each, and the numbers move with Yahoo's latency); treat it as an order of magnitude.

What the numbers say:

1. **On real data the time is `stage2_rank` (42 s of 51 s).** That stage fetches
   fundamentals, statements and earnings per symbol; the earnings fetch is a
   synchronous loop on the event loop (S-3). The mock hides all of it (0.3 s), so
   *speed work must be judged on yfinance, not the mock*.
2. **The first query after a restart costs 21 s** (S-6). It is a pure cache miss.
3. **Both real-data runs returned 0 picks and were not marked degraded.** With the LLM
   off, no name reached BUY or ACCUMULATE, so the published list is empty. This is F-5
   in P-9 happening for real, on the very first measurement: the product currently
   answers "chemical" with nothing and does not say why. It breaks the "every query
   gets a result" rule before any of the new work starts. (Cause not yet traced: it may
   be the conviction threshold with LLM confidences absent, the publication gate, or
   real data being genuinely unremarkable. Trace it before designing around it.)
   **Traced and fixed the same day (F-R3, commit after S-0):** the readiness check
   applied a 30-minute live-tick limit to *daily* bars, so from 09:15 IST every name
   was withheld as `INSUFFICIENT_DATA` ("latest price is 756 minutes old"). Daily bars
   are now judged in trading sessions. Re-run on 10 real chemical names: 0 picks became
   2 ACCUMULATE + 1 WATCH. The rest of the shortfall is real: only 3 of the 10 pass the
   screen (P-2 / P-9's caps), so the empty-list problem is fixed but the 'always a
   result matching the query' rule is still unmet for thin sectors.
4. **Themed vs main on mock:** 33 chemical names give 2 picks, which is P-2 measured.
5. **Universe hygiene (P-7):** yfinance reports `LTIM.NS`, `GMRINFRA.NS` and
   `TATAMOTORS.NS` as not found / possibly delisted. The 154-name list contains
   tickers the real adapter cannot serve, so they are silently absent from every real
   run. Fixing the list is verified-listings-only work, never a model's suggestion.

---

### S-1 · Every filtered query re-runs the whole pipeline

**Where:** `api/app.py:629`. `run_cycle` does history, indicators, status,
fundamentals, financials, earnings, news, 5 LLM analysts per ranked name and
the critic, every time.

**Fix:**
- The main cycle computes and stores the algorithmic part for **every**
  tradable symbol: indicators, factor scores, risk profile, forensics and
  probability.
- A filtered request re-ranks within the filtered set from those stored
  numbers. That is cheap arithmetic, and it keeps the ranking cross-sectional
  within the filter.
- LLM analyst verdicts are cached per (symbol, run). Only names in a filter's
  top N that have no verdict yet get analysed, then cached.
- The response names the run the scores came from and its age. Stale runs are
  refused, not served (R-3 stale-data veto).

**Test:** *"A second filtered request on the same run makes zero new LLM
calls."* Also: *"Filtered scores match what a full cycle on that subset
produces"* (parity; no silent drift between the two paths).

### S-2 · Price history downloaded twice — DONE 2026-09-29 (with S-7)

**Done:** the history cache holds one entry per symbol - the longest window fetched so far; a shorter request is a slice of it, a longer one replaces it, and a name with no data is remembered as empty (`YFinanceNSEAdapter._daily`). `as_of` still cuts after slicing. **Measured:** see S-7. The index history (`^NSEI`) keeps its own per-window key; not changed.

**Where:** yfinance cache key is `f"{symbol}:{days}"`
(`adapters/yfinance_nse.py:359`). `_query_metrics` asks for 180 days
(`api/app.py:543`) and the cycle for 400, so they never share.

**Fix:** fetch the longest window once and slice it.

### S-3 · Earnings fetched one by one, on the event loop — DONE 2026-09-29

**Result (yfinance, real network, 50 symbols, cold process; `scripts/stage2_fetch_timings.py`):**

| | before | after |
|---|---|---|
| Earnings fetch | **44.2 s** (sequential) | **8.0 s** (10 at a time) |
| Fundamentals / financials (already concurrent) | 2.1 s / 2.5 s | 2.9 s / 3.9 s (network noise) |
| Main cycle `stage2_rank` | 42.3 s | 8.0 s |
| Main cycle total | 51.3 s | 23.6 s |

Caveats: one real-network run each, so an order of magnitude; `market_state` moved from 6.7 s to 13.1 s between the runs, which is Yahoo's latency, not code. The main cycle now returns 10 picks instead of 0, but that is the F-R3 daily-bar fix, not S-3. Earnings still cost 8 s for 50 symbols because `EARNINGS_CONCURRENCY = 10`; raising it trades speed for rate-limit risk and was not tuned. `services/cycle.py::fetch_earnings` is the change; the loop is now bounded, off the event loop, keeps original symbol order downstream, logs and skips a failing symbol, and omits an empty report.

**Where:** `services/cycle.py:279-295`. This is a plain `for` loop calling
`adapter.earnings` synchronously, and it blocks the whole server.

**Fix:** `asyncio.gather` + `asyncio.to_thread`, like every other fetch in
the same function.

### S-4 · Memory reads sequential

**Where:** `services/cycle.py:404-410`. 5 awaits per symbol, one after another.

**Fix:** gather them.

### S-5 · Critic sequential

**Where:** `services/cycle.py:473-489`.

**Fix:** run the critiques concurrently, then apply the penalties in the
original order. The order matters for the result; the calls don't.

### S-6 · Filter metrics cached forever - DONE 2026-09-30 (see TRACKER S-6 for the measurement)

**Where:** `api/app.py:525-527`. The cache never expires, so market cap and
6-month return go stale until restart. The first query after a restart walks
the whole universe.

**Fix:** a TTL matching the adapter's own; warm it at startup in the
background; better, derive it from the stored run in S-1.

### S-7 · One network call per stock — DONE 2026-09-29 (with S-2)

**Done:** `YahooClient.history_batch` (one `yf.download`, grouped by ticker, all-NaN column = no data) and `YFinanceNSEAdapter.prefetch_history` (chunks of `BATCH_SIZE = 50`, best effort: a failed chunk or a name the batch did not return is left uncached and fetched singly by `history()`, so nothing is invented for a lost name). `services/cycle.py` calls it once before the per-symbol fan-out.

**Measured (real Yahoo, 154-name universe, LLM off, one fresh process per run, two runs after; `scripts/baseline_timings.py yfinance`):**

| | after S-3 (before this) | after S-2/S-7 |
|---|---|---|
| Main cycle total | 23.6 s | **16.2 s / 17.8 s** |
| `stage2_rank` | 8.0 s | 7.9 s / 7.1 s (unchanged - not history) |
| `market_state` | 13.1 s (noisy) | 5.7 s / 9.6 s |
| First themed query after restart | ~21-27 s | **22.6 s (unchanged)** |

Honest reading: about a third off the main cycle, from the history walk. The variance between the two runs (16.2 vs 17.8 s) and versus the earlier baseline (Yahoo latency moved `market_state` 13.1 s to 5.7 s between runs) is as large as some of the effect, so treat it as 'faster, roughly 6-7 s', not a precise figure. The first query after a restart did **not** improve: it is the fundamentals/info walk (S-6), which this does not touch. Not measured: the per-symbol fallback under a real batch failure (hermetic test only). The run also showed the three unservable tickers (LTIM, GMRINFRA, TATAMOTORS) still 404 - P-7.

**Where:** `adapters/yfinance_nse.py:154`. Uses `yf.Ticker` per symbol.

**Fix:** batch history with `yf.download` over many tickers at once. Keep the
per-symbol path as a fallback, and keep the existing concurrency bound so we
don't get rate-limited.

**Test:** the existing
`test_the_stream_prices_the_universe_concurrently_not_one_at_a_time` pattern:
prove the batch path makes fewer calls, not just that it returns data.

---

## Definition of done for this whole file

- Asking for **chemical** returns every eligible chemical stock, ranked among
  themselves, with the count and an honest label. It is not capped at 3.
  - **MET (2026-11-25, mock data).** Caller: `POST /api/picks/filtered` -> `run_cycle` in candidate mode (no sector cap, no pick limit). Tests: `test_filtered_picks_api.py::test_every_row_is_a_real_chemical_company_in_the_algorithms_order`, `test_candidate_mode.py::test_no_sector_cap_and_no_pick_limit_in_candidate_mode`; count `meta.eligible` (`test_filtered_top.py`). Run: 28 mock chemicals -> 27 ranked, 1 unranked with its reason, 0 not analysed. Limit: a sector with more than `research_max_candidates` (30) eligible names is cut to 30 and says so (`not_analysed`). TRACKER F-P2 now marked DONE-VERIFIED for sector queries (2026-11-25).
- A research rejection is always cited and always backfilled from the next
  ranked name. The LLM never adds a ticker or changes the order (P-9).
  - **MET.** Caller: `filtered_top.run_filtered_top` (backfill) + `research_verdict` (an uncited reject becomes a flag). Tests: `test_filtered_picks_api.py::test_a_rejected_name_is_replaced_and_every_verdict_is_stored` (through the route), `test_research_verdict.py`, `test_filtered_top.py`.
- Every query gets a result that matches it. When nothing matches exactly,
  labelled closest matches are shown with the reason, never an empty page (P-9).
  - **MET.** Tests through the route: `test_a_size_query_with_no_classification_returns_labelled_closest_matches`, `test_a_query_that_means_nothing_still_gets_an_answer`. Seen 2026-11-25: when a filter's data is missing (PSU list unavailable) there are no closest options, but the page states the reason - not an empty page.
- **Mid-cap** returns only mid caps.
  - **MET** (from the stored AMFI cut-offs). Tests: `test_size_bands.py::test_a_mid_tier_selection_contains_no_large_and_no_small`, `::test_a_mid_tier_query_returns_only_mid_caps_and_shows_the_list_date`. Not re-run on real data in this check.
- **Starter** returns only names that pass every safety filter.
  - **MET (2026-11-25).** Caller: `POST /api/picks/filtered` -> `run_cycle` with `preset.beginner`: `beginner_check` adds Beneish (published -1.78 cut-off; not computable = left out as "could not check"), and any safety gate (`hard_veto`, `risk_reward`, `kill_switch`, `data_readiness`, `size_gate`) or surveillance/circuit block removes the name into a labelled "left out for safety" section instead of listing it as AVOID. Test: `test_beginner_safety.py` (through the route, ZZ fixtures, mutation-checked). Real Yahoo, LLM off: 10 listed, none AVOID; 144 left out (135 failed, 9 could not check). The conviction floor is not treated as a safety filter (TRACKER F-P5).
- Two users can filter at once without a 409.
  - **MET (2026-11-25, hermetic).** `test_filtered_concurrency.py` - two users at once while the cycle lock is held, both answered, overlap proven, mutation-checked. See TRACKER F-P6.
- A repeat filtered query on the same run makes zero LLM calls.
  - **NOT MET.** Research calls are zero on a repeat (`test_a_repeat_request_makes_no_new_research_calls`, and after a restart), but the query reader calls the model on every request: `query_reader.read_query` has no cache, and a run on 2026-11-25 with a counting fake model made 2 reader calls for the same query twice. The API tests use the keyword reader, so they do not see it.
- Before/after timings from S-0 are written into this file.
  - **PARTLY MET.** Before: S-0 results. After: S-3 and S-2/S-7 tables in their sections (S-6 in TRACKER). S-1, S-4 and S-5 are not built, so they have no after.
- Every new module has a production caller and is in `LOAD_BEARING`. Every new
  route is authenticated or deliberately in `PUBLIC_ROUTES`.
  - **Routes MET:** `test_no_dead_modules.py::test_no_endpoint_is_public_by_accident` walks every route. **Modules: met only for the modules listed** in `LOAD_BEARING` (`test_a_load_bearing_module_has_a_live_caller`); nothing detects a new module that was never added to the list, so "every new module" cannot be proven by a test.
- A themed or filtered result is still never saved into the desk's accuracy
  record.
  - **MET.** `test_filtered_picks_api.py::test_a_filtered_result_is_never_saved_as_a_published_run` (through the route).

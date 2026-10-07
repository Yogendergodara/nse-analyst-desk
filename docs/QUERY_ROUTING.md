# Query routing — implementation reference

| | |
|---|---|
| **Date** | 2026-09-29 |
| **Status** | Design. Nothing in this file is implemented yet unless marked **EXISTS** |
| **Supersedes** | `TRACKER.md` G4 and G5, which become the H-series tasks in §12 |
| **Builds on** | `NEXT_FIXES.md` P-9 (read → rank → research with backfill), `CLAUDE.md` "The one rule that matters" |
| **Read first** | `services/query_reader.py`, `services/filtered_top.py`, `api/filtered_routes.py`, `services/cycle.py` (candidate mode), `algo/factors.py` |

---

## 1. The problem this solves

Users ask for anything:

> top 10 startups to invest · top 10 mid tier companies · best dividend stocks ·
> safe stocks for beginners · new age tech · low debt pharma · PSU banks for
> the long term · momentum stocks this month

Chemical was only one example. Today the query reader understands four
things: sector, industry, size and horizon, plus a few financial limits. Measured
on 2026-09-29 with the keyword path:

| Query | Today |
|---|---|
| top 10 startups to invest | **1 wrong stock** (CHOLAFIN, because its name contains "Invest") |
| top 10 mid tier companies | empty (no size bands) |
| best dividend stocks | empty ("dividend can't be filtered") |
| safe stocks for beginners | empty |
| top 10 new age tech companies | empty ("new", "age" treated as name words) |
| top 10 chemical companies | 33 ✅ |
| low debt pharma | 19 ✅ |

Different questions also need **different algorithms**. The best startup is
not measured the way the best dividend stock is. Ranking every query with one
composite score is why "top 10 dividend" would today be "top 10 momentum names
that happen to pay a dividend".

---

## 2. Decision: who orchestrates?

| Option | How it works | Verdict |
|---|---|---|
| **A. LLM orchestrator** | The model gets the algorithms as tools and decides which to call, in what order, with what parameters | **Rejected for the numeric path.** The same query can call different algorithms on different days, so the same stock ranks differently for no reason. It can't be replayed (A4), can't be golden-tested, is slow and costs a model call per step. And it is "the model orders the list" through a side door, which `CLAUDE.md` forbids |
| **B. Deterministic only** | Keyword rules map words to algorithms | **Rejected alone.** It can't understand "companies that could be the next big thing" or Hinglish or typos. The keyword parser is exactly what produced CHOLAFIN |
| **C. Hybrid (chosen)** | The **LLM reads** the query into a plan made of **catalogue concepts**. A **deterministic router** turns the plan into a fixed pipeline of registered algorithms. The **LLM researches** the ranked candidates with tools | Language understanding where a model is good; fixed, testable, replayable arithmetic where money is decided |

**The rule in one line:** the LLM decides **what the user means**. The router
decides **which algorithms run**. The algorithms decide **the numbers and the
order**. The LLM then decides **in or out** for each candidate, with citations.

The LLM **is** allowed to orchestrate tools in exactly one place: the research
stage (§8.2). There it may call `web_search`, `fetch_document` and news, in
any order, because its output is a cited verdict, not a number.

---

## 3. Architecture

```
user query
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 1 · Intent reader (LLM, fallback: keyword parser)      │
│  in:  query text + the concept catalogue (ids + examples)    │
│  out: QueryPlan  (concept ids + parameters, NO tickers)      │
│  validated against the catalogue; unknowns → plan.ignored    │
└─────────────────────────────────────────────────────────────┘
   │ QueryPlan
   ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 2 · Router (deterministic)                             │
│  resolve conflicts → pick ONE scoring profile → apply tilts  │
│  → apply horizon → check data requirements → build Pipeline  │
│  out: Pipeline + ExplainTrace + read_as text + plan_hash     │
└─────────────────────────────────────────────────────────────┘
   │ Pipeline
   ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 3 · Pipeline execution (algorithms only)               │
│  3a universe filters   (sector, industry, size, listing age) │
│  3b eligibility        (profile-specific data rules)         │
│  3c features           (only what the profile needs)         │
│  3d scoring profile    (declared weights over features)      │
│  3e ranking            (profile score, cross-sectional)      │
│  3f gates + labels     (vetoes, readiness, action label)     │
│  out: ranked queue with labels and flags                     │
└─────────────────────────────────────────────────────────────┘
   │ queue
   ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 4 · Research with backfill (LLM + tools) — EXISTS (P-9)│
│  per candidate: profile-specific research questions          │
│  tools: web_search, fetch_document, news, filings            │
│  → APPROVE / FLAG / REJECT (cited) → reject = next in queue  │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 5 · Assemble — EXISTS (P-9), extended                  │
│  rows in algo order · read_as · concepts applied / ignored   │
│  · profile used · trace · closest matches · meta             │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
STAGE 6 · Measure (later): IC per profile (BH-corrected), research effect
```

---

## 4. Data contracts

### 4.1 `QueryPlan`: the only thing Stage 1 may produce

```python
@dataclass(frozen=True)
class ConceptUse:
    id: str                         # must exist in CATALOGUE
    params: dict[str, Any] = {}     # validated against the concept's param schema

@dataclass(frozen=True)
class QueryPlan:
    text: str
    concepts: tuple[ConceptUse, ...]      # sector, size, preset, tilt, horizon, constraint...
    ignored: tuple[Ignored, ...]          # words/phrases the reader could not map, with why
    alternatives: tuple["QueryPlan", ...] # at most 2 other readings, for "did you mean"
    source: Literal["llm", "keywords"]
```

The LLM's JSON is parsed into this and **validated**. Any field that isn't a
concept id or a declared param is dropped and reported in `ignored`
(the existing `query_reader` pattern). **The plan never contains a symbol, a
weight, a threshold the user didn't state, or an algorithm name.**

User-stated numbers ("PE under 20", "under ₹500") come from the
**deterministic** parser, never from the model. That is already the rule in
`query_reader.py`.

### 4.2 `Concept`: one catalogue entry

```python
@dataclass(frozen=True)
class Concept:
    id: str                          # "preset.dividend"
    kind: Literal["filter", "preset", "tilt", "horizon", "constraint"]
    triggers: tuple[str, ...]        # examples for the LLM prompt AND the keyword fallback
    params: dict[str, ParamSpec]     # e.g. size.band ∈ {large, mid, small}
    eligibility: tuple[RuleRef, ...] # registry ids of data rules (filters/presets)
    profile: str | None              # scoring profile id (presets only)
    tilt: dict[str, float] | None    # weight deltas (tilts only)
    research_questions: tuple[str, ...]
    requires: frozenset[str]         # data fields; missing → concept unavailable
    min_history_bars: int | None     # overrides the 210-bar default when set
    read_as: str                     # template: "dividend payers, yield ≥ {min_yield}%"
    status: Literal["exists", "new", "blocked"]
    blocked_reason: str | None
```

### 4.3 `Step`: one registered algorithm

```python
@dataclass(frozen=True)
class Step:
    id: str                          # "factor.quality"
    stage: Literal["filter", "eligibility", "feature", "score", "gate"]
    fn: Callable                     # the real function in algo/ or compute/
    requires: frozenset[str]         # input fields
    provides: frozenset[str]         # output fields
    min_history_bars: int = 0
    tier: int                        # 0 hygiene … 8 validation (see §6)
```

### 4.4 `Profile`: a declared scoring model

```python
@dataclass(frozen=True)
class Profile:
    id: str                              # "dividend"
    weights: dict[str, float]            # feature id → weight, sums to 1
    source: str                          # where the weights come from (paper, rule, prior)
    order_by: Literal["profile_score"]   # see §7.5
    features_required: frozenset[str]
```

Weights are **declared priors with a written source**, never fitted to the
mock. Stage 6 (IC with Benjamini-Hochberg) decides later whether a profile
earns its place. If a profile shows no or negative IC on real data, it is
reported as such, not re-tuned until it looks good.

### 4.5 `ExplainTrace`: returned with every answer

```json
{
  "plan_hash": "sha256:…",
  "read_as": "Dividend payers · Mid cap · long term",
  "profile": "dividend",
  "tilts": [],
  "horizon": "long",
  "steps": [
    {"step": "filter.size", "in": 154, "out": 41},
    {"step": "eligibility.dividend_history", "in": 41, "out": 17,
     "removed": {"no dividend in last 3 years": 20, "dividend history unavailable": 4}},
    {"step": "score.profile.dividend", "in": 17, "out": 17}
  ],
  "concepts_ignored": [{"text": "best", "why": "a ranking word, not a filter"}],
  "concepts_unavailable": []
}
```

`plan_hash` is stored with the result and joins the existing decision audit
trail (A4), so a filtered answer can be replayed.

---

## 5. Concept catalogue

Status: **EXISTS** = works today · **NEW** = to build · **BLOCKED** = needs data or a decision.

### 5.1 Universe filters (`kind="filter"`)

| id | Triggers (examples) | Rule | Data | Status |
|---|---|---|---|---|
| `filter.sector` | chemical, pharma, banks, IT, auto | universe `sector` ∈ values | universe | **EXISTS** |
| `filter.industry` | specialty chemicals, agrochem, EV, defence | company tags ∩ values (tag needs a verbatim quote) | `company_tags` | **EXISTS**, tags not yet populated (G9) |
| `filter.size` | large cap, mid tier, midcap, small companies | band of live market cap vs AMFI cut-offs (rank 100 / 250); **also selects that band's own profile and gates (§5.7.1)** | market cap + 2 stored cut-offs | **NEW** (G6) |
| `filter.listing_age` | startup, new age, recently listed, IPO, new listing | listed within `years` (default 5) | **listing date** | **BLOCKED** until a real source is confirmed (§9) |
| `filter.ownership` | PSU, government, MNC | company tags `psu` / `mnc_subsidiary` with quote | `company_tags` | **NEW** (tagging) |
| `filter.index` | Nifty 50, Sensex stocks | point-in-time index membership | constituent history | **BLOCKED** (D-10) |
| `filter.price` | under ₹500, below 100 rupees | last price ≤ user's number | price | **NEW**, trivial |

### 5.2 Numeric constraints (`kind="constraint"`), all **EXISTS** in `services/themes.py`

debt/equity, P/E (absolute and vs sector), ROCE, revenue growth, market cap in
₹, 6-month return. The user states the number, or a direction ("low debt" =
lowest tercile within the filtered set; that rule already exists).

### 5.3 Presets (`kind="preset"`): each is its own eligibility + scoring profile

At most **one** preset per plan (§7.2).

#### `preset.beginner` · triggers: beginner, safe, starter, first time, low risk
- **Eligibility:**
  - size ∈ {large, mid}, or large/mid tags if `filter.size` is unavailable, with a label
  - GARCH volatility forecast below the filtered-set median (`advanced.fit_garch`, `risk.forecast_volatility`)
  - Amihud illiquidity percentile ≤ 50 (`signals.amihud_illiquidity`, `illiquidity_percentile`)
  - no forensic veto (`factors.forensic_vetoes`)
  - Altman Z not in the distress zone (`forensics.altman_z_score`)
  - not under surveillance or in a circuit band (`ScripStatus.blocked`)
  - Kalman beta ≤ 1.2 (`views.kalman_beta`)
- **Profile `beginner`:** quality 0.40 · low_vol 0.35 · value 0.15 · momentum 0.10
- **Research asks:** anything a first-time investor would regret not knowing (governance, pledges, pending litigation, cyclicality)
- **Read as:** "Beginner-safe: large/mid cap, below-median volatility, liquid, clean books"
- **Status:** NEW. Every input already exists

#### `preset.dividend` · triggers: dividend, income, yield, passive income
- **Eligibility:** paid a dividend in each of the last 3 financial years. **Unknown history is `None` and excluded as "dividend history unavailable". It is never treated as "pays nothing".** A confirmed zero is a real 0
- **New features (`algo/dividend.py`):**
  - `trailing_yield` = dividends in the trailing 12 months ÷ price
  - `payout_ratio` = DPS ÷ EPS
  - `fcf_coverage` = FCF ÷ dividends paid
  - `consistency` = years paid out of the last 5
  - `dps_growth_3y`
- **Profile `dividend`:** trailing_yield 0.35 · fcf_coverage 0.25 · consistency 0.20 · dps_growth_3y 0.10 · quality 0.10
- **Flags:** payout ratio above 100% ("paying more than it earns"), yield in the top 2% of the set ("yield trap?")
- **Research asks:** is the dividend at risk of a cut; is there a one-off special dividend inflating the yield
- **Data:** dividend history from the adapter. **Verify** that yfinance returns it for NSE names; if not, BLOCKED
- **Status:** NEW

#### `preset.startup` · triggers: startup, new age, new-age tech, next big thing, IPO stocks
- **Eligibility:** `filter.listing_age` (≤ 5 years) + at least 60 sessions of history. **This concept overrides the 210-bar minimum** (`services/cycle.py:176`), otherwise every recent listing is dropped before ranking
- **Short-history indicators:** the default `compute_all` needs about 200 bars (EMA200). The startup path uses a short-history set (EMA20/50, RSI, ATR, realised vol, return since listing). EMA200 is `None`, never back-filled
- **New features (`algo/new_listing.py`):**
  - `rev_growth_yoy`, `rev_cagr_since_listing`
  - `gross_margin_trend` (slope over available quarters)
  - `cash_runway_quarters` = cash ÷ quarterly operating burn (`None` if profitable: "not burning")
  - `dilution` = % change in share count since listing
  - `return_since_listing`
  - `lockin_expiry_near` (flag, if the IPO date and lock-in rule are known)
- **Profile `startup`:** rev_growth 0.35 · gross_margin_trend 0.20 · cash_runway 0.20 · momentum_since_listing 0.15 · (−)dilution 0.10
- **Not used:** P/E and ROCE, which are meaningless when losses are normal
- **Research asks:** path to profitability, cash needs, promoter or VC selling after lock-in, competitive moat
- **Read as:** "Recently listed, including demergers and IPOs of established companies (last 5 years), ranked for growth and cash runway" (changed 2026-10-05: the 5-year rule also passes demergers and mature IPOs; narrowed only once listing route and founding year are tagged, NEXT_FIXES P-10)
- **Status:** BLOCKED on the listing-date source, then NEW. The largest item in this file

#### `preset.turnaround` (advanced) · triggers: turnaround, recovery, comeback
- **Eligibility:** Piotroski F-score up ≥ 2 year on year, or Altman Z moving out of distress
- **Profile:** piotroski_delta 0.35 · z_delta 0.25 · CUSUM upward break 0.20 (`signals.cusum_break`) · momentum 0.20
- **Status:** NEW, after the four above

### 5.4 Tilts (`kind="tilt"`): change the weights, not who is eligible

The base is `factors.WEIGHTS` (**EXISTS**: momentum 0.35, quality 0.15,
value 0.15, low_vol 0.15, growth 0.20).

| id | Triggers | Profile weights | Extra features |
|---|---|---|---|
| `tilt.growth` | growth, fast growing, high growth | growth 0.50 · momentum 0.20 · quality 0.20 · value 0.10 | — |
| `tilt.value` | value, cheap, undervalued | value 0.50 · quality 0.30 · momentum 0.20 | Piotroski < 4 is a flag: "possible value trap" |
| `tilt.momentum` | momentum, trending, strong stocks, breakout | momentum 0.60 · quality 0.20 · low_vol 0.20 | ADX, `sector_relative_strength`, `factor_momentum` |
| `tilt.quality` | quality, strong business, compounders | quality 0.60 · low_vol 0.20 · value 0.20 | gross profitability, accruals, Piotroski |
| `tilt.defensive` | defensive, stable, low volatility | low_vol 0.60 · quality 0.30 · value 0.10 | GARCH, max drawdown |
| `tilt.contrarian` (advanced) | oversold, beaten down, mean reversion | uses `hurst_band` (mean-reverting only, corrected bands), `mean_reversion_half_life`, RSI | swing horizon only |
| `tilt.breakout` (advanced) | breakout, near highs | `patterns.support_resistance`, ADX > 22, volume ratio | swing horizon only |

Two tilts combine by averaging their weight vectors ("growth at a reasonable
price" = growth + value). A maximum of two are allowed; a third is reported in
`ignored`.

### 5.5 Horizons (`kind="horizon"`)

| id | Triggers | Effect |
|---|---|---|
| `horizon.swing` | default, short term, weeks | the current funnel; momentum multiplier 1.0 |
| `horizon.positional` | 1–3 months, medium term | momentum × 0.8, quality × 1.2 |
| `horizon.long` | long term, years, SIP, retirement | momentum × 0.5, quality × 1.5, value × 1.3, forensic weight up; technical tilts disallowed |
| `horizon.intraday` | today, intraday, scalping | **refused:** "daily data only; intraday is not supported", with no fallback ranking |

Multipliers are applied to the profile weights, then re-normalised.

### 5.6 Things that are never concepts

| The user says | Handling |
|---|---|
| best, top, good, strong (alone), invest, stocks, companies, shares | ranking words, stripped. **Never a name filter** (fixes CHOLAFIN) |
| a real company name ("Tata Chemicals") | whole-word match on a company's full name (≥ 2 words, or an exact ticker). That is the only name matching |
| penny stocks | `ignored`: "not supported by policy: very illiquid, manipulation risk" |
| ESG, halal, green | `ignored`: "no data source for this" (until one exists) |
| "stocks that will double", "guaranteed" | `ignored`: "no measurable definition"; normal ranking shown in closest matches |

### 5.7 Every concept has its own algorithm stack, basic and advanced

Startup is not the only concept with its own algorithm. **Every** concept that
can be primary (a preset, a size band, a sector) has its own stack:

- **Basic:** transparent ratios and rules a user can check by hand.
- **Advanced:** the statistical, forensic and ML algorithms from §6.
- **Profile:** declared weights over the sleeves.
- **Gates:** safety rules specific to that group.

Weights are **declared priors**. The paper cited shows the *emphasis*
(for example, quality matters more in small caps). It does not supply the
numbers. Stage 6 measures whether each profile works.

#### 5.7.1 Size bands: their own profiles, not just a filter

When a size band is the primary concept (no preset), its profile ranks the
list. "Top 10 mid tier" is ranked the way mid caps should be judged, not with
the one-size default.

| | **Large cap** (`size.large`) | **Mid cap** (`size.mid`) | **Small cap** (`size.small`) |
|---|---|---|---|
| **What matters** | Quality, valuation discipline, trend | Growth runway **with** quality; liquidity starts to matter | Avoiding junk first; growth second (Asness et al. 2018, *Size Matters, If You Control Your Junk*) |
| **Basic** | ROCE, P/E vs sector, debt/equity, 6/12-month return, dividend yield | 3-year revenue growth, ROCE, debt/equity, P/E vs sector, 6/12-month return, promoter pledge | revenue growth, ROCE, debt/equity, interest coverage, promoter pledge, 6-month return |
| **Advanced** | gross profitability (Novy-Marx 2013), Piotroski F, `kalman_beta`, GARCH volatility, `sector_relative_strength`, SUE / earnings drift, HMM regime weights | gross profitability, Piotroski F, accruals ratio, Beneish veto, GARCH volatility, `sector_relative_strength`, SUE / drift, `factor_momentum`, `amihud_illiquidity` | Beneish M, Altman Z, accruals ratio, Piotroski F, `amihud_illiquidity`, `cusum_break` / `downside_break`, `idiosyncratic_volatility`, GARCH |
| **Profile weights** | quality 0.30 · momentum 0.25 · value 0.20 · low_vol 0.15 · growth 0.10 | growth 0.30 · quality 0.30 · momentum 0.20 · value 0.10 · low_vol 0.10 | quality 0.40 · growth 0.25 · value 0.15 · momentum 0.15 · low_vol 0.05 |
| **Extra gates** | none beyond the always-on gates | Amihud illiquidity percentile ≤ 70 | Amihud percentile ≤ 50; Beneish **and** Altman must both be measurable (unmeasured = "insufficient data" row, not a pass); promoter pledge > 25% = AVOID with the reason |
| **Research asks** | competitive position, capital allocation | can growth continue; governance; promoter pledges | promoter background, related-party dealings, auditor changes, liquidity of the stock |

#### 5.7.2 Sectors: the same sleeve, different metrics

Some metrics are **wrong** for some sectors, not merely weak:
- debt/equity and ROCE are meaningless for a bank, because debt is its raw
  material;
- P/E misleads at the top of a commodity cycle, because earnings peak exactly
  when the stock is most expensive.

So a sector changes **which metric fills each sleeve**. The weights still come
from the primary profile.

| Sector group | Value sleeve | Quality sleeve | Growth sleeve | Excluded metrics | Advanced / research-only |
|---|---|---|---|---|---|
| **Banks, NBFCs, insurance** | P/B vs sector | ROE, ROA | loan / AUM growth, if available | debt/equity, ROCE, gross profitability | NIM, GNPA/NNPA, CASA, credit cost: **verify availability**; if unavailable, research questions only, never a score |
| **IT / services** | P/E vs sector, EV/EBIT | operating margin (operating income ÷ revenue, not Yahoo's EBIT, which carries other income; since 2026-10-05) level and stability (std over 8 quarters), FCF ÷ PAT | revenue growth, constant-currency if available | — | deal wins, attrition (research) |
| **Pharma / healthcare** | P/E vs sector | gross margin, ROCE, R&D ÷ sales if available | revenue growth | — | USFDA observations, warning letters (research) |
| **Cyclicals** (metals, commodity chemicals, cement, auto) | EV/EBITDA vs its **own 5-year median** (not P/E) | margin vs its own cycle average, interest coverage | volume growth, if available | raw P/E | capacity utilisation, input-cost trend (research) |
| **Specialty chemicals** | P/E vs sector | ROCE, gross profitability, asset turnover | revenue growth | — | customer concentration, capex cycle (research) |
| **Utilities, infra, power** | dividend yield, P/B | interest coverage, debt ÷ EBITDA | capacity addition, if available | — | regulatory changes (research) |
| **FMCG / consumer staples** | P/E vs its **own 5-year median** (staples trade at a permanent premium, so vs sector is the wrong comparison) | ROCE, gross margin stability, FCF ÷ PAT | volume growth, if available, else revenue growth | — | rural demand, input costs, distribution reach (research) |
| **Consumer durables / discretionary** | P/E vs sector | ROCE, inventory turnover, working-capital days | revenue growth | — | demand cycle, same-store sales for retail (research) |
| **Capital goods / industrials / defence** | P/E vs sector | ROCE, working-capital days, operating cash ÷ EBITDA | revenue growth | — | order book ÷ sales, order inflow (research: rarely in vendor data) |
| **Energy (oil & gas)** | EV/EBITDA vs own 5-year median (cyclical) | net debt ÷ EBITDA, interest coverage | — | raw P/E | refining / marketing margins, government pricing (research) |
| **Telecom** | EV/EBITDA | net debt ÷ EBITDA, FCF | revenue growth | P/E (depreciation-heavy, often loss-making) | ARPU, subscriber adds, spectrum dues (research) |
| **Realty** | P/B | net debt ÷ equity, operating cash flow | revenue growth (lumpy, so a 3-year average) | P/E (revenue recognition is lumpy) | pre-sales / bookings, land bank (research) |
| **Internet & consumer tech** (added 2026-10-05) | price ÷ sales (market cap ÷ last filed revenue) | operating margin, gross margin, operating cash ÷ assets (negative while it burns cash, which is the point) | revenue growth | P/E, ROE, profit growth (undefined or sign-flipped on a loss), debt/equity | GMV / order growth, take rate, contribution margin, cash burn and runway, path to profitability, customer acquisition cost (research) |
| **Healthcare services**: hospitals, diagnostics, devices (added 2026-10-05) | EV/EBITDA (needs net debt: declared, unmeasured, so P/E carries the sleeve), P/E | ROCE, ROE, operating margin, operating cash ÷ EBITDA | revenue growth | — | revenue per occupied bed, occupancy, bed additions, test volumes and realisation, regulatory price caps (research) |
| **Everything else** | the default sleeves (`algo/factors.compute`) | | | | |

**Every sector in the universe is mapped** (`adapters/universe.py::_CORE`, 188
names, checked 2026-10-05):

| Universe sector | Group |
|---|---|
| Banking | Banks, NBFCs, insurance |
| Financials | Banks, NBFCs, insurance (NBFC / insurer). **Holding companies** in it: tag `holding_co` → operating metrics dropped, research asks about the discount to NAV |
| IT | IT / services |
| Pharma | Pharma: drug makers only (hospitals moved out 2026-10-05) |
| Healthcare Services | Healthcare services (hospitals, diagnostics, devices) |
| Internet & Consumer Tech | Internet & consumer tech |
| Chemicals | Specialty chemicals, unless tagged `commodity_chemicals` → Cyclicals |
| Metals | Cyclicals |
| Auto | Cyclicals (volumes follow the cycle) |
| Energy | Energy (oil & gas) |
| Power | Utilities, infra, power |
| Infra | Utilities, infra, power; cement names tagged `cement` → Cyclicals |
| FMCG | FMCG / consumer staples |
| Consumer Durables | Consumer durables / discretionary |
| Capital Goods | Capital goods / industrials / defence |
| Telecom | Telecom (3 names: always "ranked within 3", never a Top 10) |
| Realty | Realty |

A new sector added to the universe without a mapping falls back to the default
sleeves, and a test fails until someone maps it deliberately (the same pattern
as `PUBLIC_ROUTES`).

Each sector mapping is a dict in `algo/profiles.py`
(`SECTOR_SLEEVES[group][sleeve] = [feature ids]`). The universe `sector` maps
to a group through a fixed table. A sector with no mapping uses the default and
says so in the trace.

#### 5.7.3 How the profile is chosen (precedence)

```
weights  = preset profile        if a preset is present
         else size profile       if a size band is present
         else default            (factors.WEIGHTS)
weights  = blend(weights, tilts) (max 2 tilts, §5.4)
weights  = apply_horizon(weights, horizon)   (§5.5)
sleeves  = SECTOR_SLEEVES[group] for each symbol's own sector (§5.7.2)
gates    = always-on ∪ preset gates ∪ size gates
```

Example: "long-term mid-cap chemical growth stocks" uses the `size.mid`
weights, blended with `tilt.growth`, adjusted by `horizon.long`. Each stock's
sleeves are filled with the specialty- or commodity-chemical metrics, and the
mid-cap gates apply.

---

## 5b. Scoring mechanics: exact, the same for every profile

Precision comes from doing the same arithmetic the same way every time. This
is how one profile score is computed. It lives in `algo/profiles.py::score`.

1. **Point in time.** Every feature uses only data available at the run's
   `as_of`. The backtest applies the same rule. The existing look-ahead tests
   extend to every new feature.
2. **Missing is `None`.** A feature that couldn't be measured is `None`, never
   0 and never imputed at ranking time. (Training imputation, A10, is a
   separate path.)
3. **Coverage rule per request.** A feature is used only if it's measured for
   at least **70%** of the eligible set. Otherwise it's dropped for this
   request, its weight is redistributed proportionally within its sleeve, and
   the trace says so: "dividend growth dropped: measured for 9 of 17".
4. **Winsorise, then standardise, within the eligible set.**
   - **At least 20 names:** clip at the 2.5th and 97.5th percentiles, then
     z-score.
   - **15–19 names:** use percentile ranks instead of z-scores, which are
     robust at small n.
   - **Several sectors:** when the set spans at least 2 sectors with at least 5
     names each, standardise **within sector** (sector-neutral, as
     `factors.compute` already does). Otherwise standardise across the whole set.
5. **Direction.** Each feature declares `higher_is_better`, and the router
   flips the sign where needed. Never infer direction from data.
6. **Sleeve score** = weighted mean of its available features' standardised
   values. Weights within a sleeve are declared in `algo/profiles.py`.
7. **Profile score** = Σ (sleeve weight × sleeve score) over the sleeves
   available for that symbol, ÷ Σ available sleeve weights.
   - **Under 60% of the profile's weight available:** the symbol is not ranked.
     Its row shows "insufficient data: scored on 2 of 5 sleeves".
   - **Otherwise:** it's ranked, with a flag "scored on 4 of 5 sleeves".
8. **Regime.** The existing regime weighting (`regime_hmm.regime_weights`,
   rule vote) multiplies sleeve weights exactly as it does today, and is shown
   in the trace.
9. **Ordering.** Sort by profile score descending. Ties are broken by lower
   Amihud illiquidity, then by symbol ascending, so the order is fully
   deterministic.
10. **Gates after scoring.** A vetoed stock keeps its rank position and shows
    AVOID with the reason (P-9). Gates never re-order the list.
11. **Precision.** Compute in float64 and round only for display (1 decimal).
    Store the unrounded score.
12. **Accuracy is measured, not assumed.**
    - **IC:** each profile's Spearman IC at its own horizon, BH-corrected
      across **all profiles × horizons together** (`algo/ic.py`).
    - **Inverted profiles:** a negative IC is reported as "inverted", which is
      the louder finding.
    - **Quintile check:** the quintile spread (`ic.quantile_spread`) confirms
      the IC isn't driven by one extreme name.

**Constants to put in `algo/profiles.py` with a comment each:**
`COVERAGE_MIN = 0.70`, `WINSOR = (0.025, 0.975)`, `Z_MIN_N = 20`,
`RANK_MIN_N = 15`, `SLEEVE_WEIGHT_MIN = 0.60`, `SECTOR_NEUTRAL_MIN = (2, 5)`.
These are **policy bounds, not fitted values**. Changing one needs a written
reason, never "the mock looked better".

---

## 6. Algorithm registry: every existing algorithm, basic to advanced

All of these **EXIST** (inventory 2026-09-29). The router may only use a
registered `Step`. Adding an algorithm means registering it, with a test.

| Tier | Layer | Algorithms (module) | Used by |
|---|---|---|---|
| 0 | **Data hygiene** | corporate-action adjustment (`data/corporate_actions.adjusted_history`), tick gate (`data/ingest_quality`), readiness + staleness (`publication.assess_readiness`), trading calendar (`domain/constants`) | every pipeline, always on |
| 1 | **Indicators** | `ema`, `rsi`, `macd`, `atr`, `adx`, `bollinger`, `vwap`, `realised_vol` (`compute/indicators`) | all profiles; short-history subset for startup |
| 2 | **Patterns + regime** | `find_pivots`, `support_resistance`, `patterns.detect`; `regime.classify`; HMM `regime_hmm.fit_cached`, `regime_weights` | breakout tilt; regime weighting of every profile |
| 3 | **Factors** | five sector-neutral sleeves + `gross_profitability` (`algo/factors.compute`) | base of every profile |
| 4 | **Forensics** | `piotroski_f_score`, `altman_z_score`, `beneish_m_score`, `accruals_ratio`, `standardised_unexpected_earnings`, `earnings_drift_signal` (`algo/forensics`) | vetoes (all), quality, value-trap flag, turnaround, beginner |
| 5 | **Statistical signals** | `amihud_illiquidity`, `hurst_exponent`/`hurst_band`, `mean_reversion_half_life`, `cusum_break`, `downside_break`, `factor_momentum`, `sector_relative_strength` (`algo/signals`); `leadlag.build_network` | liquidity (beginner), contrarian, momentum, turnaround |
| 6 | **ML ranking** | logistic ranker + isotonic calibration (`algo/ranker`), GBDT (`algo/gbdt`), LTR metrics `ndcg`/`precision_at_k` (`algo/ltr`) | default profile ordering (§7.5); evaluation |
| 7 | **Risk + portfolio** | GARCH (`advanced.fit_garch`), `forecast_volatility`, `historical_var`, `parametric_var`, `max_drawdown`, `size_position`, `correlation_matrix`, `diversify`, `gap_risk_haircut`; HRP (`portfolio.hrp_weights`), Black-Litterman, `kalman_beta`, `idiosyncratic_volatility` (`algo/views`) | defensive, beginner, levels and sizing on every row |
| 8 | **Validation** | `information_coefficient`, `benjamini_hochberg`, `ic_decay`, `quantile_spread` (`algo/ic`); `purged_walk_forward` (`algo/training`); `population_stability_index`, `detect_drift` (`algo/mlops`); `expected_calibration_error` | Stage 6: does each profile predict anything |

**New algorithms this design adds (all deterministic):**

| Module | Functions | For |
|---|---|---|
| `algo/dividend.py` | `trailing_yield`, `payout_ratio`, `fcf_coverage`, `dividend_consistency`, `dps_growth` | `preset.dividend` |
| `algo/new_listing.py` | `revenue_cagr`, `gross_margin_trend`, `cash_runway_quarters`, `dilution`, `return_since_listing` | `preset.startup` |
| `compute/indicators.py` | `short_history_indicator_set` (no EMA200; `None`, not back-filled) | `preset.startup` |
| `algo/profiles.py` | `PROFILES`, `score(profile, features)`, `blend(tilts)`, `apply_horizon` | the router |
| `algo/forensics.py` | `piotroski_delta`, `altman_delta` | `preset.turnaround` |

---

## 7. The router: deterministic rules

`services/query_router.py::route(plan: QueryPlan, data: DataAvailability) -> Pipeline`.
A pure function: same plan + same data availability → same pipeline, byte for
byte.

### 7.1 Order of operations
1. **Validate:** drop unknown concept ids and invalid params → `ignored`.
2. **Refusals first:** `horizon.intraday` → return a refusal pipeline.
3. **Data check:** for each concept, `concept.requires ⊆ data.available`. If
   not, the concept is `unavailable`, with the reason (e.g. "size needs
   market-cap cut-offs"). A filter that is unavailable empties the main list
   and closest matches relaxes it; that behaviour **EXISTS**.
4. **Filters:** AND of every filter and constraint.
5. **Preset:** at most one (§7.2). It supplies extra eligibility rules and the
   profile.
6. **Profile:** preset profile, else `default` (`factors.WEIGHTS`); then
   tilts (§5.4), then horizon multipliers (§5.5), then re-normalise.
7. **Eligibility:** the default data rules (history, tradable, not suspended),
   with `min_history_bars` from the preset if it sets one.
8. **Minimum set size:** fewer than 15 eligible → "ranked within N" label,
   never "Top 10". This **EXISTS**.
9. **Gates:** always on, not removable by any concept: forensic veto,
   surveillance/circuit, readiness, kill switch.
10. **Research questions** = union of the concepts' questions.
11. **Trace + `read_as` + `plan_hash`.**

### 7.2 Conflicts

| Conflict | Rule | Shown as |
|---|---|---|
| two presets ("safe dividend") | the first-named is primary; the second's **eligibility** still applies, its profile doesn't | "Beginner-safe · dividend payers" |
| preset vs explicit filter ("beginner small cap") | the explicit filter wins for size; every **safety** rule of the preset stays | "Beginner-safe (small cap by your request; size rule overridden)" |
| filters that jointly empty the set ("startup beginner") | no special case: AND, then closest matches relaxes one concept at a time (**EXISTS**) | "No recent listing passes the beginner-safety rules. Closest: …" |
| more than 2 tilts | first two by position in the text | the third in `ignored` |
| technical tilt + long horizon | tilt dropped | `ignored`: "breakout is a short-term signal" |

### 7.3 Data availability

`DataAvailability` is computed once per request from the stored run and the
adapter's capabilities, for example `{"market_cap", "dividends", "listing_date": False, …}`.
The router never assumes a field exists.

### 7.4 Determinism guarantee

`plan_hash = sha256(canonical_json(plan))`, `pipeline_hash =
sha256(canonical_json(pipeline))`. Both are stored. The golden tests (§11)
assert the pipeline for each golden plan.

### 7.5 What orders the list (verify before building)

Today candidate mode orders by the **ranker's probability** (`algo/ranker`,
trained on the default target). A profile that changes factor weights would
**not** change that order.

- **Rule:** under a preset or tilt, order by the **profile score**. Show the
  ranker probability as a column, not as the order.
- **Under `default`,** keep today's ranker order.
- **Verify first:** read `ranker.rank` to confirm how the factor composite and
  the ML probability combine, and write the finding here before implementing.

**Finding (H1, measured 2026-09-29, mock data, ML weight 0.0):**

`ranker.rank` computes `blended = 0.65 * technical_score + 0.35 * (factor_composite * 1.5)`
(± a regime adjustment), calibrates it, and blends in the ML probability only at the model's
stage weight (0.0 until a model is promoted past shadow). The composite uses the fixed default
`factors.WEIGHTS`.

| Set | n | Spearman(final order, technical score) | Spearman(final order, factor composite) | technical range | composite range |
|---|---|---|---|---|---|
| Chemicals | 33 | **0.989** | 0.670 | -4.55 … 6.08 | -0.93 … 0.80 |
| 150 mixed | 150 | **0.994** | 0.728 | -4.55 … 6.68 | -1.15 … 1.07 |

**Consequence:** today's order is, to a first approximation, the technical trend score. The
composite's contribution is bounded by roughly +/-0.5 against a technical spread of about +/-4,
and its 0.67-0.73 correlation with the order is largely the momentum sleeve agreeing with the
technical score. So a profile that reweights the factor sleeves (dividend, beginner, mid cap,
growth...) would change **almost nothing** if it were fed through `rank` as it stands. §7.5's rule
stands and is now evidence-backed: **under a preset, size profile or tilt, the list is ordered by
the profile score (§5b), and the ranker probability is shown as a column only.** Under `default`,
today's order is kept, and the technical dominance is documented rather than hidden.

**Amended 2026-10-05: a single sector is not "default".** With the ranker ~99% technical, a plain
sector query ("top 10 chemical") never let that sector's sleeves (§5.7.2) touch the order. Now,
when every sector the plan selects maps to ONE sleeve group (and no industry filter is present),
the list is ordered by the profile score: default weights over each name's own sector sleeves,
ranked for "default weights, <sector> sector sleeves". Sectors that span groups ("healthcare" =
pharma + hospitals, "consumer" = FMCG + durables) and company-name queries keep the ranker order:
no one sleeve set fits them. A profile with its own sleeves (startup, dividend, turnaround) is
unaffected and never says "sector sleeves".

Before / after on real Yahoo (LLM off, 2026-10-05; same data, only the router changed). Ranker
probability in brackets; profile score after the arrow.

| Query | Before: ranker order | After: profile-score order | Sleeve features dropped (measured / names) |
|---|---|---|---|
| top 10 chemical (10 names) | NAVINFLUOR (.71), BERGEPAINT (.40), AARTIIND, ASIANPAINT, GRASIM, PIDILITIND, ATUL, DEEPAKNTR, SRF, UPL | ATUL 0.6, NAVINFLUOR 0.4, AARTIIND 0.3, DEEPAKNTR 0.3, GRASIM 0.1, SRF -0.1, PIDILITIND -0.2, BERGEPAINT -0.3, ASIANPAINT -0.4, UPL -0.8 | roce 0/10 (Yahoo has no ROCE) |
| top pharma stocks (14 names, top 10 shown) | AUROPHARMA (.82), LAURUSLABS, DIVISLAB, MANKIND, EMCURE, ZYDUSLIFE, ANTHEM, TORNTPHARM, DRREDDY, SUNPHARMA | AUROPHARMA 0.5, DIVISLAB 0.5, TORNTPHARM 0.4, LAURUSLABS 0.3, SUNPHARMA 0.3, ZYDUSLIFE 0.2, LUPIN 0.1, EMCURE 0.1, MANKIND 0.1, CIPLA -0.3 (DRREDDY, ANTHEM out; LUPIN, CIPLA in) | roce 0/14, roe 1/14: pharma quality rests on gross margin alone |
| top internet stocks (9 names; MEESHO unrankable, 206 bars) | LENSKART (.83), NYKAA, PAYTM, ETERNAL, NAUKRI, GROWW, SWIGGY, POLICYBZR | ETERNAL 0.6, LENSKART 0.6, NYKAA 0.2, GROWW 0.1, PAYTM -0.1, NAUKRI -0.3, SWIGGY -0.4, POLICYBZR -0.6 | none |

Every number above comes from one run on one day; no threshold was tuned to it, and the change in
order is not evidence that the new order is better. That is what the IC report is for.

**Margins: operating income, not Yahoo's EBIT (2026-10-05, owner's decision).** Yahoo's "EBIT" is
pre-tax profit plus interest expense, so it carries interest and investment income (NAUKRI: EBIT
margin 65%, operating margin 32%). The margin measure in the IT, internet, healthcare-services
and cyclicals quality sleeves is now `operating_margin` = operating income ÷ revenue; EBIT stays in
the statements for display and the forensic screens (Altman, Beneish) only. No operating-income
line means `None`, and the coverage rule applies. The other-income row flag stays.

Before / after on real Yahoo (LLM off, same day, only the margin measure changed; profile score
shown to 1 dp, so equal displays can still be ordered):

| Query | Before (EBIT margin) | After (operating margin) |
|---|---|---|
| top internet stocks (9; MEESHO unrankable) | ETERNAL 0.6, LENSKART 0.6, GROWW 0.1, NYKAA 0.0, PAYTM -0.1, NAUKRI -0.2, SWIGGY -0.4, POLICYBZR -0.6 | LENSKART 0.6, ETERNAL 0.6, GROWW 0.1, NYKAA 0.1, PAYTM -0.2, NAUKRI -0.2, SWIGGY -0.4, POLICYBZR -0.7 |
| top IT stocks (11; top 10 shown, LTIM not served) | TECHM 0.6, COFORGE 0.4, PERSISTENT 0.2, TCS 0.1, HCLTECH 0.1, OFSS -0.2, MPHASIS -0.3, WIPRO -0.3, LTTS -0.3, INFY -0.4 | TECHM 0.6, COFORGE 0.4, PERSISTENT 0.3, HCLTECH 0.1, TCS 0.1, OFSS -0.2, MPHASIS -0.3, LTTS -0.3, WIPRO -0.3, INFY -0.4 |

Small moves: quality is 15% of the default weights and the margin is one of two or three quality
measures. ETERNAL (an operating loss, positive EBIT) moves from first to second; which sleeves keep
it there was not broken down. The operating margin was measured for every internet and IT name.

**EBITDA: operating income + depreciation (2026-10-07, owner's decision).** Before this,
EBITDA was EBIT + depreciation, so other income lowered `debt_to_ebitda` (utilities, energy and
telecom quality) and `ocf_to_ebitda` moved the other way. Now `derived_features` builds it from
operating income. With operating income or depreciation missing, EBITDA is `None`; it never falls
back to EBIT. The Power and Energy cases in `test_sector_sleeves.py` pass, and their strict-xfail
markers are gone.

Before / after on real Yahoo (LLM off, 2026-10-07). Both runs used one process and the same
cached statements, and only EBITDA's construction differed. Before was run twice, with after in
between, and gave the same order both times. Profile score is shown to 1 dp; ranker probability is
in brackets where the order is the ranker's.

| Query | Before (EBIT + dep.) | After (operating income + dep.) |
|---|---|---|
| top power stocks (10) | NTPC 0.5, ENRIN 0.5, NHPC 0.3, ADANIPOWER 0.2, NTPCGREEN 0.2, SJVN -0.2, TATAPOWER -0.2, TORNTPOWER -0.3, POWERGRID -0.3, ADANIGREEN -0.5 | NTPC 0.5, ENRIN 0.5, NHPC 0.2, NTPCGREEN 0.2, ADANIPOWER 0.2, SJVN -0.2, TATAPOWER -0.2, TORNTPOWER -0.3, POWERGRID -0.3, ADANIGREEN -0.5 |
| top energy stocks (9) | GAIL 0.7, BPCL 0.3, OIL 0.2, PETRONET 0.2, ONGC 0.1, COALINDIA 0.1, IOC -0.2, RELIANCE -0.6, HINDPETRO -0.8 | GAIL 0.6, BPCL 0.3, OIL 0.2, PETRONET 0.2, ONGC 0.1, COALINDIA 0.1, IOC -0.2, RELIANCE -0.6, HINDPETRO -0.7 (order unchanged) |
| top healthcare stocks (pharma + hospitals: ranker order) | AUROPHARMA (.80), LAURUSLABS (.80), DIVISLAB (.76), EMCURE (.72), MANKIND (.72), ZYDUSLIFE (.65), ANTHEM (.64), TORNTPHARM (.44), ALKEM (.42), DRREDDY (.35) | identical: spans two sleeve groups, so the ranker orders it and no EBITDA measure touches the order |
| top capital goods stocks (16; top 10 shown) | HAL 0.6, BEML 0.5, POLYCAB 0.4, LT 0.3, SIEMENS 0.3, SUPREMEIND 0.2, CPPLUS 0.1, PREMIERENE 0.0, BEL 0.0, WAAREEENER 0.0 | HAL 0.6, BEML 0.5, POLYCAB 0.4, LT 0.3, SIEMENS 0.3, SUPREMEIND 0.2, CPPLUS 0.1, PREMIERENE 0.1, WAAREEENER 0.0, BEL 0.0 |
| top telecom stocks (4) | BHARTIARTL 0.8, INDUSTOWER -0.1, BHARTIHEXA -0.3, IDEA -0.5 | BHARTIARTL 0.8, INDUSTOWER -0.1, IDEA -0.3, BHARTIHEXA -0.4 |

Coverage did not change: every name in these lists that has an EBIT line also has an operating
income line. PETRONET and SUPREMEIND have no debt/EBITDA in either run because long-term debt is
missing. The largest gaps between EBIT and operating income were IDEA (EBIT ₹56,075cr against an
operating loss of ₹3,123cr), RELIANCE, COALINDIA, HAL, GAIL and NHPC.

IDEA moving up in telecom is the change working as designed, even though it looks wrong. IDEA's
EBITDA falls from ₹77,584cr to ₹18,386cr, which makes debt/EBITDA worse. On ocf/EBITDA, though,
the same cash flow now sits over a much smaller EBITDA, and telecom quality weights the two
equally. With 4 names, there is no cross-sectional ranking to speak of. As above, a changed order
is not evidence of a better one.

**Which ratio moved IDEA (measured with the per-row breakdown, 2026-10-07).** One process on
real Yahoo, EBIT-based EBITDA and then operating-income EBITDA. Telecom has 4 names, so measures
are standardised by percentile rank (rule 4) and z takes only the values ±1.30 and ±0.43. Quality
carries 17.6% of IDEA's score, split equally between the two measures, so each measure is worth
±0.115 at the extremes.

| IDEA, quality sleeve | Before (EBIT + dep.) | After (operating income + dep.) |
|---|---|---|
| debt/EBITDA | 1.88, last of 4, z -1.30, contribution -0.115 | 7.93, last of 4, z -1.30, contribution -0.115 |
| ocf/EBITDA | 0.24, last of 4, z -1.30, contribution -0.115 | 1.01, 2nd of 4, z +0.43, contribution +0.038 |
| profile score | -0.453 | -0.301 |

The whole move (+0.153) is ocf/EBITDA. Debt/EBITDA quadrupled but IDEA was already last, and a
rank cannot fall below last, so its contribution did not change. That is a property of percentile
standardisation on a tiny set: the size of a change is invisible when the rank stays the same.
Momentum, low volatility and growth were identical in both runs. (The scores differ slightly from
the table above because prices had moved since that run: INDUSTOWER 0.0, BHARTIHEXA -0.5.)

**debt/EBITDA is not net debt, and the panel says so.** No feed carries cash or short-term debt,
so the numerator is long-term debt only. Whenever `debt_to_ebitda` is scored,
`ProfileResult.caveats` (`MEASURE_CAVEATS`) passes this to the trace and to "How this was ranked",
under "Measures narrower than their name". On the runs above it appears for power, energy and
telecom, and not for capital goods or healthcare. Power and energy quality rest on debt/EBITDA
alone (interest coverage is never measured), so those panels show this caveat and the
single-measure line together.

**A sleeve left with one measure says so.** `ProfileResult.thin_sleeves` -> trace -> the "How this
was ranked" panel, e.g. "Pharma quality rests on gross margin alone (roce, roe not measured)"
(seen in the browser on real Yahoo, 2026-10-05).

---

## 8. Where the LLM is used

### 8.1 Stage 1: intent reader (**EXISTS**, extended)
- **Prompt:** the catalogue's `id`, `kind`, `triggers` and param schemas, plus
  the sector and tag vocabularies. The instruction: "return a QueryPlan; use
  only these ids; never name companies or tickers; put anything you can't map
  in `ignored`".
- **Accept any valid plan**, including size-only or preset-only ones. Today a
  reading without a sector is thrown away (`query_reader.py:217`, task H3).
- **Ambiguity:** the model may return up to two `alternatives`. The UI shows
  "Read as: startups · did you mean: small caps?". The model's confidence is
  **not** used for anything.
- **Fallback:** the keyword parser uses the same `triggers` lists, so both
  paths share one vocabulary.
- **Hinglish, typos ("mid tire"):** the LLM handles these. Also add common
  misspellings to `triggers` for the fallback.

### 8.2 Stage 4: research (**EXISTS**, extended)
- **Agentic tool use is allowed here:** `web_search`, `fetch_document` (SSRF
  guard on), news, and filings when available. Keep a maximum of tool calls per
  candidate (setting `research_max_tool_calls`, proposed 6).
- **Questions come from the plan** (§5.3). For example, a dividend candidate
  is asked about dividend-cut risk.
- **Output** is the existing cited APPROVE / FLAG / REJECT.
- **A reject can also be "doesn't match the request"** ("this is a holding
  company, not a chemical maker"), with a citation.

### 8.3 Offline: company tagging (**EXISTS**, not yet run)
Industry, PSU and MNC tags from each company's own description, with a verbatim
quote. Run once, stored, and re-run when the universe changes.

### 8.4 The LLM never
Picks an algorithm, sets a weight, invents a threshold, names a ticker,
produces a score, or changes the order.

---

## 9. Data sources to confirm

| Need | Candidate source | Check | If it fails |
|---|---|---|---|
| Size cut-offs | AMFI half-yearly list (rank 100 / 250 values only) | personal-use decision recorded (G6) | size stays unavailable |
| Dividend history | yfinance `Ticker.dividends` | returns NSE history for 10 known payers and 10 known non-payers | `preset.dividend` BLOCKED. **Checked 2026-09-30: passes (10/10 and 10/10), series only; Yahoo's summary dividend fields are wrong (0.0 for ITC/ONGC/...), and an empty series for an unresolvable symbol is NOT "pays nothing". See TRACKER H10.** |
| Listing date | yfinance `firstTradeDate…` field; NSE equity list `DATE OF LISTING` | the field is present **and correct** for 10 known recent IPOs; check NSE's terms | `preset.startup` BLOCKED, with no guessing from history length. A long history gap is not a listing date | **Checked 2026-09-30: passes for an age test (9/10 exact, 0 wrong on 154 names); it is Yahoo's first price date, not an official listing date. See TRACKER H11.**
| Share count history | yfinance `get_shares_full` / balance sheet | exists for recent listings | `dilution` = `None`; the profile drops that weight and says so |
| Filings | exchange announcements | licensing | research uses web + news only, and says so |

---

## 10. Response contract (additions to today's `/api/picks/filtered`)

```json
{
  "read_as": "Dividend payers · Mid cap · long term",
  "alternatives": ["Dividend payers · all sizes"],
  "concepts_applied": ["preset.dividend", "filter.size", "horizon.long"],
  "concepts_ignored": [{"text": "best", "why": "ranking word"}],
  "concepts_unavailable": [{"id": "filter.size", "why": "no market-cap cut-offs"}],
  "profile": {"id": "dividend", "weights": {"trailing_yield": 0.35}},
  "trace": {},
  "rows": [], "closest_matches": [], "meta": {}
}
```

The UI (G10) shows `read_as` with one-click correction, the profile name
("Ranked for: dividend income"), and a collapsible "How this was ranked" panel
built from `trace`.

---

## 11. Tests

| Test | Proves |
|---|---|
| **Golden plans:** ~30 real user-style queries → expected `QueryPlan` (keyword path) and expected `Pipeline` | Stage 1 fallback and the router are stable. List below |
| **Router determinism:** same plan twice → identical `pipeline_hash` | no hidden state |
| **The LLM can't choose algorithms:** a model reading containing `algorithm`, `weights`, `threshold` or a ticker → all dropped into `ignored` | §8.4 |
| **CHOLAFIN:** "top 10 startups to invest" never returns a company because its name contains a query word | §5.6 |
| **Per-profile null:** on a random-walk universe, each profile's IC is not significant after BH | profiles don't manufacture signal |
| **Published constants:** size bands 1–100 / 101–250 / 251+ (SEBI circular SEBI/HO/IMD/DF3/CIR/P/2017/114) | transcription errors |
| **Refusal:** a concept whose data is missing → `unavailable` with a reason, main list empty, closest matches shown | "always answer, never widen silently" |
| **`None` ≠ 0:** unknown dividend history is excluded as unavailable, not ranked as a zero yield | honesty rule |
| **Startup history override:** a 90-session listing is eligible under `preset.startup` and not under `default` | §5.3 |
| **Safety floor:** a forensic-veto stock is AVOID under every preset and tilt, including beginner | §7.1 step 9 |
| **Profile ordering:** under `preset.dividend` the order follows the dividend score, not the ranker probability | §7.5 |
| **Intraday refusal** | §5.5 |

**Golden query set (start with these, grow to ~30):**

| Query | Expected plan |
|---|---|
| top 10 startups to invest | `preset.startup` (unavailable until listing date) · ignored: top, invest |
| top 10 mid tier companies | `filter.size{mid}` |
| mid tire companies | `filter.size{mid}` (typo trigger) |
| best dividend stocks | `preset.dividend` |
| safe stocks for beginners | `preset.beginner` |
| top 10 new age tech companies | `preset.startup` + `filter.sector{Internet & Consumer Tech}` (was IT until 2026-10-05) |
| top 10 chemical companies | `filter.sector{Chemicals}` |
| low debt pharma | `filter.sector{Pharma}` + constraint debt low |
| PSU banks for the long term | `filter.sector{Banks}` + `filter.ownership{psu}` + `horizon.long` |
| momentum stocks | `tilt.momentum` |
| cheap quality stocks | `tilt.value` + `tilt.quality` |
| safe dividend stocks | `preset.beginner` (primary) + dividend eligibility |
| beginner small cap | `preset.beginner` + `filter.size{small}` (conflict rule) |
| intraday stocks for today | `horizon.intraday` → refused |
| penny stocks | ignored (policy) |
| stocks under 500 rupees | `filter.price{max: 500}` |
| Tata Chemicals | company name match (single stock view) |

---

## 12. Implementation tasks (also in `TRACKER.md` §H)

In order. Each is one commit, with the usual method: trace, failing behavioural
test, implement, prove the caller, update the tracker with what was and wasn't
done.

| # | ID | Task | Files | Depends | Done when |
|---|---|---|---|---|---|
| 1 | H1 | **Verify §7.5**: how `ranker.rank` orders candidates; write the finding into this doc | `algo/ranker.py` | — | finding recorded |
| 2 | H2 | Ranking words stripped; name matching whole-word, full name only (**replaces G3**) | `services/themes.py`, `query_reader.py` | — | CHOLAFIN test |
| 3 | H3 | Accept size-only / preset-only / tilt-only LLM readings (**replaces G4**) | `query_reader.py:217` | — | "top 10 mid tier companies" read as `filter.size{mid}` by the LLM |
| 4 | H4 | `QueryPlan` + `Concept` + catalogue skeleton, with the existing concepts ported (sector, industry, constraints, size, horizon) | new `domain/concepts.py`; `query_reader.py` returns a plan | H3 | old tests pass, golden set v1 passes |
| 5 | H5 | `algo/profiles.py`: scoring mechanics §5b (coverage, winsorise, z/rank, sector-neutral, sleeve and profile score, deterministic ties) | new | H1 | tests for each numbered rule in §5b, including the coverage drop and the "scored on k of n sleeves" refusal |
| 5a | H5a | Default + 5 tilts + horizon multipliers as profiles | `algo/profiles.py` | H5 | weights sum to 1; per-profile null test |
| 5b | H5b | **Size profiles** `size.large` / `size.mid` / `size.small` with their gates (§5.7.1) | `algo/profiles.py`, catalogue | H5, H9 for classification | "top 10 mid tier" is ordered by the mid-cap profile; small-cap junk gate test (unmeasured Beneish = insufficient data, not a pass) |
| 5c | H5c | **Sector sleeve definitions** `SECTOR_SLEEVES` (§5.7.2): banks without D/E or ROCE, cyclicals on EV/EBITDA vs own 5-year median, and so on. Verify each feature's data availability first | `algo/profiles.py`, `algo/factors.py` | H5 | "a bank is never scored on debt/equity"; "a cyclical at peak earnings is not ranked cheap on P/E"; unavailable bank metrics → research-only, never a score |
| 6 | H6 | Router: `services/query_router.py`, rules §7.1–7.4, trace, hashes | new | H4, H5 | determinism + conflict tests |
| 7 | H7 | Wire router into `/api/picks/filtered`; candidate mode takes a `profile` and orders by it | `filtered_routes.py`, `cycle.py` | H6 | profile-ordering test; `LOAD_BEARING` entries |
| 8 | H8 | `preset.beginner` (all inputs exist) | `domain/concepts.py` | H7 | safety-floor + beginner tests |
| 9 | H9 | Size bands with AMFI cut-offs (**= G6**) | reference file, `query_reader.SizeBands` | decision | mid tier returns mid caps |
| 10 | H10 | Verify the dividend data source (§9); then `algo/dividend.py` + `preset.dividend` | new | H7 | `None ≠ 0` test, or BLOCKED with evidence |
| 11 | H11 | Verify the listing-date source (§9); record the result | adapter | — | source confirmed or BLOCKED with evidence |
| 12 | H12 | `short_history_indicator_set` + startup history override | `compute/indicators.py`, `cycle.py` | H11 | history-override test |
| 13 | H13 | `algo/new_listing.py` + `preset.startup` | new | H12 | startup golden queries |
| 14 | H14 | `filter.ownership` (PSU/MNC) via company tags; `filter.price` | tags, catalogue | G9 | PSU golden query |
| 15 | H15 | Research questions per concept; tool-call cap; "doesn't match the request" reject | `agents/research_verdict.py` | G7 | cited mismatch reject test |
| 16 | H16 | Response contract §10 + UI "Read as / Ranked for / How this was ranked" (**with G10**) | route, `Picks.tsx` | H7 | checked in the running app |
| 17 | H17 | Advanced: `tilt.contrarian`, `tilt.breakout`, `preset.turnaround` | catalogue, `algo/forensics.py` | H7 | null tests (Hurst bands!) |
| 18 | H18 | Golden set to ~30 + real-model run of every golden query, results recorded good or bad (**extends G12**) | tests, tracker | all | recorded |
| 19 | H19 | Stage 6: IC per profile with BH, in the research-effect report | `services/research_effect.py`, `algo/ic.py` | H7 | says "cannot tell yet" honestly on thin data |

---

## 13. Open decisions for the owner

1. **Startup = "listed within 5 years".** Is 5 the right number? Should it also
   require revenue growth?
2. **Beginner rules:** is Kalman beta ≤ 1.2 and below-median volatility the
   right strictness?
3. **Profile weights** in §5.3–5.4 are declared starting priors, not fitted.
   Accept them as the starting point, knowing Stage 6 may show some profiles
   don't work.
4. **Penny stocks:** refuse by policy (proposed), or support with a warning?
5. ~~**FinBERT (§14.6)**~~ **Decided 2026-09-29:** approved, on the conditions in
   §14.6. `CLAUDE.md` now says a fixed, version-pinned classifier counts as an
   algorithm, not as the LLM.
6. **Size and sector profile weights** (§5.7) are declared priors as well.
   Accept them as a starting point, or change them now, before any
   measurement. Don't change them after looking at results on the mock.
7. **Small-cap pledge veto at 25%:** strict enough?

---

## 14. Not yet in the project: newer methods to add

Everything in this section was **checked as absent** from `backend/alphadesk`
on 2026-09-29 (grep for each name; the only hit was FinBERT, mentioned in a
comment as *not* implemented). Nothing already in the project is repeated
here. Each entry gives: what it is, why it's needed here, the reference, where
it goes, and how it's checked.

Every method below is **deterministic arithmetic or a fixed, version-pinned
model**. None of them is an LLM producing a number. Each one must beat or match
what it replaces on IC (Stage 6), or it doesn't ship.

### 14.1 Query understanding

| # | Method | Why | Reference | Where | Check |
|---|---|---|---|---|---|
| N1 | **Fuzzy trigger matching** (Damerau-Levenshtein, `rapidfuzz`) | The keyword fallback misses typos like "mid tire", "pharama" and "dividand". Today a typo becomes an ignored word or, worse, a name filter | Damerau 1964 | `query_reader` fallback, over the catalogue `triggers` only (never over company names) | golden typos; "a typo never becomes a name filter" |
| N2 | **Semantic search over company descriptions** (sentence embeddings + pgvector) | "Companies making EV batteries" or "semiconductor plays" match no tag word. Migration 001 already has `VECTOR(1024)` columns and `handlers.py:219` says "keyword fallback until pgvector embeddings are populated": **never populated** | Reimers & Gurevych 2019 (Sentence-BERT); a local 1024-dim multilingual model such as BGE-M3 (Chen et al. 2024), which also covers Hindi / Hinglish | `data/company_tags.py`: embed each company's own description once; query → cosine top-k **within the real universe** | Recall only: a semantic hit is shown as "possible match" until a quoted tag confirms it. The similarity cut-off is a declared constant, with a null test (random text matches nothing) |

### 14.2 Ranking signals (fill gaps in existing sleeves)

| # | Method | Why | Reference | Concepts | Check |
|---|---|---|---|---|---|
| N3 | **Residual momentum**: momentum of returns net of market beta | Plain momentum is partly just beta, and it crashes when the market turns. Residual momentum is steadier. `kalman_beta` already exists to compute the residual | Blitz, Huij & Martens 2011 | `tilt.momentum`, momentum sleeve in every profile | null test; IC vs plain momentum |
| N4 | **Volatility-scaled momentum**: scale the momentum weight by target vol ÷ recent momentum-factor vol | Momentum's worst losses cluster in high-volatility periods. Scaling cuts the crash risk | Barroso & Santa-Clara 2015; Daniel & Moskowitz 2016 | momentum weight in every profile | a high-vol regime lowers the weight; weights still sum to 1 |
| N5 | **52-week-high proximity** = price ÷ 52-week high | A documented, simple breakout / anchoring signal. Only `support_resistance` exists today | George & Hwang 2004 | `tilt.breakout`, momentum sleeve | published formula test |
| N6 | **Quality-minus-junk composite**: profitability + growth + safety + payout | The quality sleeve today is ROCE + gross profitability. QMJ is the precise published definition, and it's what makes the small-cap profile's "control your junk" real | Asness, Frazzini & Pedersen 2019 | quality sleeve; `size.small`, `preset.beginner` | each component tested; null test |

### 14.3 Risk estimation

| # | Method | Why | Reference | Where | Check |
|---|---|---|---|---|---|
| N7 | **Ledoit-Wolf shrinkage correlation** | `risk.correlation_matrix` is the plain sample correlation (`.corr()`), which is noisy with few names or short history (startups, 60 bars). That noise drives `diversify` and beta | Ledoit & Wolf 2004 | `algo/risk.correlation_matrix` | on random returns, shrunk correlations sit nearer 0 than sample ones; the matrix is positive-definite |

### 14.4 Learned ranking (gated: only after enough real outcomes)

| # | Method | Why | Reference | Gate | Check |
|---|---|---|---|---|---|
| N8 | **Learning-to-rank per profile** (LambdaMART; LightGBM `lambdarank` objective) | Declared weights are a starting point. With enough outcomes per profile, a model trained on *ranking* quality can replace them. `algo/ltr.py` has the NDCG metrics, but there's no LTR trainer | Burges 2010 | the existing cold-start ladder per profile (shadow → candidate → champion); **no real outcomes exist yet** | must beat declared weights on out-of-sample NDCG@10 **and** IC, purged walk-forward |
| N9 | **Meta-labelling**: a second model predicts whether a primary pick (or a research APPROVE) will actually work | It answers "is research helping?" per profile with a number, and can later set how much a research verdict counts | López de Prado 2018, *Advances in Financial Machine Learning*, ch. 3 | Stage 6, after the research-effect report has ≥ 30 matured verdicts per group | AUC vs 0.5 with a standard error (`auc_beats_chance` exists) |

### 14.5 Uncertainty and explanation (every row)

| # | Method | Why | Reference | Where | Check |
|---|---|---|---|---|---|
| N10 | **Rank range by bootstrap**: resample the eligible set, recompute standardisation and scores, report the 5th–95th percentile rank | "Rank 3" and "rank 3, could be anywhere from 2 to 9" are different claims. Users should see which | Efron 1979 | `algo/profiles.py` → row field `rank_range` | a clear leader has a narrow range; a near-tie has a wide one; deterministic seed |
| N11 | **Conformal intervals** on the ML probability | The isotonic-calibrated probability is a point estimate. Split conformal gives coverage-guaranteed intervals with no distribution assumption | Vovk, Gammerman & Shafer 2005; Angelopoulos & Bates 2021 | `algo/ranker` output | empirical coverage ≈ nominal on held-out data |
| N12 | **TreeSHAP explanations** for the GBDT ranker | GAPS M-10 (explainability) is open. Linear profiles don't need it (contribution = weight × z, exact); the tree model does | Lundberg et al. 2020 | "How this was ranked" panel | contributions sum to the model output |

### 14.6 Text signals: FinBERT (**approved by the owner 2026-09-29, conditional**)

| # | Method | Why | Reference | Where | Check |
|---|---|---|---|---|---|
| N13 | **FinBERT headline sentiment**, upgrading the lexicon in `algo/news_sentiment.py` | See "Why it's needed" below | Araci 2019 (model `ProsusAI/finbert`, trained on Financial PhraseBank, Malo et al. 2014) | `news_sentiment.score_headline`; model version pinned; runs locally | must beat the lexicon on IC, or it's not adopted |

**Why it's needed.** Headline sentiment is not decoration here. It feeds three
things (traced 2026-09-29):
1. the news analyst's deterministic score (`agents/analysts.py:112`), and so
   conviction and the action label;
2. position health, where it carries 15% of the weight (`algo/health.py:28`);
3. the evidence pack every analyst and the research stage see
   (`algo/evidence.py:316`).

The lexicon it uses today is a fixed phrase list. Its own docstring says it has
"no context and no negation handling": *"results were not as bad as feared"*
scores as **negative**. Every headline that matches no phrase is `None`, which
is honest but means those headlines count for nothing. FinBERT reads the whole
sentence, so it handles negation, comparisons ("profit falls less than
expected") and headlines with no listed phrase.

**Why it might not help (and so must be measured).**
- It's trained on English financial news, not Indian headlines specifically.
- Yahoo gives only a few headlines per NSE stock (4 were seen for RELIANCE).
- Nothing yet shows headline sentiment predicts returns here at all.

**Conditions (the owner's approval covers these, not an unconditional switch):**
1. **Measure first:** run the lexicon on real headlines and record how many come
   back `None`. If coverage is already high and the negation errors are rare,
   say so. FinBERT may not be worth its cost.
2. **An optional extra**, like LightGBM (`pip install -e ".[nlp]"`). Without it,
   the lexicon runs exactly as today and the logs say which scorer is active.
   This is the repo's standard degrade path.
3. **Version-pinned, run locally,** with no network call at scoring time. The
   model version is stored with every score, so an old score can be explained.
4. **Materiality stays with the lexicon.** FinBERT gives a sentiment, not a
   1–5 materiality. "Fraud" and "regulatory probe" still come from the phrase
   list.
5. **FinBERT's "neutral" is a measurement** (0.0 is correct there). A headline
   it wasn't run on stays `None`.
6. **Adopted only if** its IC beats the lexicon's on the same headlines,
   BH-corrected with the other signals (Stage 6). Otherwise it stays off, with
   the result recorded.
7. **Cost:** BERT-base is about 110M parameters, adds several hundred MB of
   PyTorch to the image, and runs in roughly tens of ms per headline on CPU.
   Measure this, and cache scores per headline hash.

### 14.7 Validation across many profiles (overfitting guard)

With ~20 profiles × 3 horizons, some will look good by luck. IC with BH covers
the signal test. These two cover the backtests:

| # | Method | Why | Reference | Where | Check |
|---|---|---|---|---|---|
| N14 | **Deflated Sharpe ratio** | It corrects each profile's backtest Sharpe for how many profiles were tried | Bailey & López de Prado 2014 | backtest report per profile | published formula test |
| N15 | **Probability of backtest overfitting** (CSCV) | It measures how often the in-sample best profile is below median out of sample | Bailey, Borwein, López de Prado & Zhu 2017 | the Stage 6 report | on random profiles PBO ≈ 0.5 (the null) |

### 14.8 Concept-specific evidence (facts and flags, not scores)

| # | Item | Why | Reference | Where |
|---|---|---|---|---|
| N16 | **IPO long-run underperformance** disclosure on every `preset.startup` answer | On average, recent IPOs have underperformed for 3–5 years after listing. A "top startups" list without that fact misleads | Ritter 1991 | a fixed note on the answer + a research question |
| N17 | **Lock-in expiry flag** | Prices tend to fall around lock-up expiry, when insiders can first sell | Field & Hanka 2001; lock-in periods per SEBI ICDR Regulations: **verify the current periods before coding them** | `preset.startup` row flag |
| N18 | **CAMELS-style bank sleeve**: capital adequacy (CRAR), asset quality (GNPA, NNPA, provision coverage), earnings (ROA, NIM), liquidity (CASA) | Banks need these, not D/E or ROCE (§5.7.2) | the RBI supervisory framework (CAMELS) | bank quality sleeve; **data availability unverified**: if the vendor lacks them, research questions only, never a score |

### 14.9 Considered and rejected (so nobody adds them later)

| Method | Why not |
|---|---|
| LSTM / Transformer price forecasting | Too little clean data (154 names, synthetic history), severe overfitting risk, and no published evidence it beats simple factors out of sample after costs in a setting like this |
| Reinforcement learning | There's no sequential decision to optimise. Already rejected in GAPS §8.3 |
| An LLM producing scores, or its embeddings fed straight into a score | `CLAUDE.md`: no model produces a number, and embeddings are used for recall only (N2) |
| Social-media sentiment | No licensed data source, and easy to manipulate on small caps |

### 14.10 Order to add them (tasks H20–H37 in `TRACKER.md`)

| # | ID | Item | Priority | Depends |
|---|---|---|---|---|
| 1 | H20 | Remaining sector groups + full sector mapping + "unmapped sector fails a test" (§5.7.2) | HIGH | H5c |
| 2 | H21 | N1 fuzzy trigger matching | HIGH | H4 |
| 3 | H22 | N7 Ledoit-Wolf correlation | HIGH | — |
| 4 | H23 | N6 quality-minus-junk quality sleeve | HIGH | H5 |
| 5 | H24 | N3 residual momentum | MEDIUM | H5 |
| 6 | H25 | N5 52-week-high proximity | MEDIUM | H5 |
| 7 | H26 | N4 volatility-scaled momentum weight | MEDIUM | H24 |
| 8 | H27 | N10 bootstrap rank range on every row | MEDIUM | H5 |
| 9 | H28 | N16 IPO disclosure + N17 lock-in flag (verify the SEBI periods first) | MEDIUM | H13 |
| 10 | H29 | N2 semantic search: populate the pgvector columns, recall-only "possible match" | MEDIUM | H4, G9 |
| 11 | H30 | N12 TreeSHAP for the GBDT ranker | LOW | — |
| 12 | H31 | N14 deflated Sharpe per profile | MEDIUM | H19 |
| 13 | H32 | N15 PBO / CSCV | MEDIUM | H19 |
| 14 | H33 | N18 bank CAMELS sleeve: data check first | MEDIUM | H5c |
| 15 | H34 | N11 conformal intervals | LOW | real outcomes |
| 16 | H35 | N13 FinBERT: approved, conditional (§14.6); measure the lexicon's `None` rate first; must beat the lexicon on IC | MEDIUM | — |
| 17 | H36 | N8 learning-to-rank per profile: gated on real outcomes | LOW | real outcomes |
| 18 | H37 | N9 meta-labelling of research verdicts: gated on ≥ 30 matured verdicts per group | LOW | H19 |


---

## 15. Implementation status (2026-09-30)

What was built from this document, what was not, and what building it found. The per-task
evidence and test names are in `TRACKER.md` (§G, §H); this is the summary a reader of the design
needs. Everything below was verified on the mock; the route was also run once on real Yahoo data
(all eight query types below), and **no real language model has run any of it** (the configured
key returns 401), so how a model reads these queries is unmeasured.

### 15.1 Built and wired (each has a production caller and a `LOAD_BEARING` entry)

| Design | Built as |
|---|---|
| §4 catalogue, `QueryPlan` | `domain/concepts.py`; `QueryReading.plan`; a model's output is validated against it (an algorithm, weight, threshold or ticker is dropped and reported) |
| §5b scoring mechanics | `algo/profiles.score_profile`, one test per rule 2-9 and 11, mutation-checked |
| §5.4 tilts, §5.5 horizons | 5 tilts (two combine), positional / long multipliers, intraday refused |
| §5.7.1 size profiles + gates | `algo/size_profiles.py`; the small-cap junk gate treats an unmeasurable Beneish / Altman as "insufficient data", never a pass |
| §5.7.2 sector sleeves, all sectors | `SECTOR_SLEEVES` / `SECTOR_GROUP`; a sector added to the universe without a mapping fails a test |
| §7 router | `services/query_router.route`; pure, hashed, safety gates in every pipeline |
| §7.5 order | `order_by = ranker` only when nothing changes the default; otherwise the profile score. A single sleeve group of sectors counts as a change (2026-10-05) |
| `preset.beginner`, `preset.startup` | `algo/presets.py`, `algo/new_listing.py`; eligibility is checked before ranking |
| N1 fuzzy triggers, N7 Ledoit-Wolf | `services/fuzzy.py`; `risk.ledoit_wolf_covariance` |

### 15.2 Where the build differs from the design, and why

1. **Tilt on the default base replaces the weights; on a size / preset base it is averaged 50/50.**
   The design says "blend" without saying how. Yours to change.
2. **Metrics no feed carries are declared and left unmeasured**, not substituted: net debt,
   interest expense, inventory, cash, dividends in the profile path, volume growth, capacity, and
   anything that needs a multi-year history (a multiple against its own 5-year median). The
   coverage rule drops them with a stated reason. Consequences: FMCG's value sleeve cannot be
   scored today (ranked on 4 of 5 sleeves), cyclicals' value rests on P/B, the startup profile has
   no cash-runway leg.
3. **Rule 8 (regime multiplies sleeve weights "exactly as it does today") has nothing to
   reproduce:** `regime_hmm.regime_weights` has no production caller. `score_profile` accepts
   multipliers; nothing feeds them.
4. **N7 was applied differently from the table.** The premise ("noise drives `diversify`") does not
   hold at the 0.80 threshold (independent noise among 15 assets over 60 days never exceeds ~0.55),
   and shrinking toward the identity turns a true 0.90 pair into ~0.26. Shrinkage is used when the
   sample matrix is invalid (fewer days than stocks) or on request, not by default.
5. **A forensic veto is not a beginner eligibility exclusion**: the always-on gate shows the name
   AVOID in place, as §11's safety-floor test says.
6. **The startup history floor is 64 bars, not 60** (the 63-bar relative strength is otherwise
   filled with a made-up 0.0); `ema200` and the 52-week high are `None` under 200 bars.
7. **`preset.startup` implies the listing-age filter**; there is no separate `filter.listing_age`.

### 15.3 Not built

`filter.ownership` (PSU / MNC) and `filter.price` (H14); research questions reaching the research
prompt (H15, the questions are attached to the pipeline but not asked); `tilt.contrarian`,
`tilt.breakout`, `preset.turnaround` (H17); IC per profile with Benjamini-Hochberg (H19 / Stage 6);
`preset.dividend` (the source check passed, the feature module and preset were not built);
alternatives ("did you mean") and the "How this was ranked" panel (H16); the real-model runs of the
golden set (blocked on a working key); the FinBERT signal.

### 15.4 Data findings (the ones that change how a feature must be written)

* **Dividends:** use the `Ticker.dividends` series only. Yahoo's summary fields are wrong for
  NSE (`trailingAnnualDividendRate` is 0.0 for ITC, ONGC, POWERGRID, HUL, IOC, NTPC). An empty
  series for a symbol that also has no prices (a renamed ticker) is *unknown*, not "pays nothing".
* **Listing date:** Yahoo's first-trade date equals the NSE listing day for 9 of 10 known IPOs and
  mis-flags none of the 154 universe names; it is the start of Yahoo's data for an old company, so it
  supports an age test, never a displayed "listed on".
* **Size bands, market-cap units, illiquidity percentile:** see the H9 / H5b tracker rows.

### 15.5 Real-data run (Yahoo, LLM off, research scripted to approve)

| Query | Result |
|---|---|
| top 10 chemical companies | 10 names, default weights, ranker order (since 2026-10-05: Chemicals sector sleeves, profile-score order, §7.5) |
| top 10 mid tier companies | 10 real mid caps, mid profile, ordered by profile score (one AVOID kept in place) |
| safe stocks for beginners | 10 listed, 114 excluded with reasons (volatility, liquidity, beta, unverifiable) |
| top 10 chemical growth companies | same 10 names, reordered by the growth tilt |
| large cap banks for the long term | "All 8 ranked within Banking · Large cap", large profile, long horizon, "banks" read as "bank" and shown |
| top 10 startups | "All 2 ranked within ..." (MANKIND, LICI): the universe holds two recent listings |
| intraday stocks for today | refused; no rows, no fallback |
| pharama companies | typo read as "pharma" and shown |

On real data ROCE and ROE fall below the 70% coverage rule for the mid and beginner sets, so
quality rests on gross profitability and debt/equity there; the trace says so. First query after a
start is ~16 s (the metrics walk); a beginner query took ~41 s.

### 15.6 Ranking signals as built (H23 onward)

#### H23 · Quality minus junk (N6): the quality sleeve of `size.small` and `preset.beginner`

`algo/qmj.py`, following Asness, Frazzini & Pedersen (2019). Every variable is ranked across the
names being scored and the rank is z-scored, so one wild filing cannot dominate. A component is the
rank-z of the mean of its variables. The quality sleeve is the four components at 0.25 each, which
is the paper's Quality = z(Profitability + Growth + Safety + Payout). The overrides reach the
profile through `Profile.sleeve_overrides`. Every other sleeve stays the sector's, and banks and
holding companies keep their own quality sleeve: leverage, the O-score and the Z-score mean nothing
for a lender.

| Component | Measured | Paper's, not measured |
|---|---|---|
| profitability | GPOA, ROE, ROA, CFOA, GMAR, ACC | - |
| growth | change over **2 years** in GPOA, ROE, ROA, CFOA, GMAR (paper: 5) | - |
| safety | -beta (OLS, 1 year daily), -idiosyncratic vol, -LT debt/assets, -Ohlson O, Altman Z (original) | EVOL (5 years of ROE) |
| payout | EISS (-log share change), DISS (-change in LT debt / assets) | NPOP (no buyback feed) |

Each deviation is listed in `qmj.DEVIATIONS`: CFOA without capex, accruals that include cash, LT
debt only, and the O-score without its GNP deflator, which only shifts every name equally. A share
count that moves by 25% or more up, or 20% or more down, in a year is taken as a split, bonus or
consolidation, so EISS is left unmeasured rather than called dilution. A variable measured for fewer
than 5 names is not ranked. A name with fewer than half of a component's variables gets no score
for that component.

Tests (`test_qmj.py`, plus one through the app):
- Ohlson's published coefficients.
- Rank-z has mean 0 and sd 1, and a 1e12 outlier changes nothing.
- **Null:** 20 identical companies get no component at all, not an invented order.
- Fewer than 5 names, or under half the variables, gives None.
- Leverage lowers safety and lost profit lowers profitability.
- Dilution lowers payout; a 1:1 bonus is not counted.
- A stock that is exactly twice the index has beta 2 and zero idiosyncratic vol.
- The quality sleeve is QMJ for small caps and beginners but not for banks, and it survives a
  horizon rebuild.
- Through the app, a small-cap query's non-bank quality measures are all `qmj_*`.

Real Yahoo, LLM off, 2026-10-07. Before = the same run with the overrides switched off in-process:

| Query | Before (sector quality) | After (QMJ) |
|---|---|---|
| top small cap stocks (15 names) | ATUL 0.8, DEEPAKNTR 0.7, BEML 0.4, SOBHA 0.2, ACC 0.2, AARTIIND 0.1, BANDHANBNK 0.0, WHIRLPOOL -0.0, CROMPTON -0.2, IRB -0.2 | ATUL 1.1, DEEPAKNTR 0.4, BEML 0.3, AARTIIND 0.3, SOBHA 0.2, UBL 0.1, BLUESTARCO 0.1, BANDHANBNK 0.0, SJVN -0.0, WHIRLPOOL -0.2 |
| safe stocks for beginners (27 eligible) | LUPIN 1.0, TECHM 0.9, SUNPHARMA 0.9, WIPRO 0.8, ONGC 0.7, COALINDIA 0.7, CIPLA 0.6, NTPC 0.3, HEROMOTOCO 0.2, ULTRACEMCO 0.1 | LUPIN 0.9, SUNPHARMA 0.6, HINDUNILVR 0.5, CIPLA 0.5, DIVISLAB 0.5, NTPC 0.4, TECHM 0.4, TVSMOTOR 0.3, WIPRO 0.3, COALINDIA 0.2 |

All four components were measured for every non-bank row in both lists. Before the change, quality
for these sets rested on one measure in 4 of the 12 sectors' sleeves (ROCE 0/9 and 0/12 measured,
ROE 1/12); none of those single-measure lines remain. The bank (BANDHANBNK) is still scored on ROA
alone. **Not measured:** per-variable coverage inside each component. The run that would have
counted it was rate-limited by Yahoo (HTTP 429), so how many of a component's variables were
measured for each name is unknown. Growth needs the third statement, which Yahoo serves only for
some names. A changed order is not evidence of a better one; that is Stage 6's job, and on real data
it cannot say anything for about a year.

#### H24 - Residual momentum (N3): measured beside plain momentum, not ranked on

`algo/residual_momentum.py`, after Blitz, Huij & Martens (2011). The signal is the 12-1-month sum
of a stock's market-model residuals, divided by their standard deviation. The deviations are in the
module docstring:
- market model only (no Indian Fama-French factors);
- daily returns, because the live feed holds about 400 sessions;
- beta estimated over the available history, not 36 months;
- the residual keeps its intercept. With an estimation window barely longer than the formation
  window, subtracting alpha would remove the drift being measured.

Wired into the backtest's factor panel (`services/backtest._pick_at`) as `residual_momentum` and
`momentum_12_1`, over every name with history. The IC report tests both, BH-corrected with the other
factors. **It replaces nothing in any sleeve**: a new signal replaces an old one only after it beats
it on IC.

Tests: **null**, in a rising market with no stock-specific trend (30 draws x 40 stocks), plain
momentum's rank correlation with beta averages 0.36 while residual momentum's is -0.004; a planted
own-trend beats a same-beta trendless stock in 28+ of 30 draws in a falling market; under a year of
returns, or a flat index, gives None; the backtest IC report measures both.

**Real prices, 2026-10-07.** One batched Yahoo download of adjusted closes, today's 188-name
universe (187 with data), 987 sessions, 33 non-overlapping 21-session periods from October 2023.
Survivorship bias: names delisted in the window are missing.

| Signal | Mean monthly rank IC | sd | t | p | Hit rate | Survives BH (0.10) |
|---|---|---|---|---|---|---|
| residual momentum | +0.024 | 0.167 | +0.82 | 0.42 | 48% | no |
| plain 12-1 momentum | +0.020 | 0.189 | +0.60 | 0.55 | 52% | no |
| residual - plain | +0.004 | | +0.41 | | | |

Neither is distinguishable from zero, and residual momentum is not distinguishable from plain.
Thirty-three months cannot tell an IC of 0.02 from nothing (that needs roughly 200+). The product's
momentum sleeve uses neither: it is the 63-day relative strength plus distance from the 52-week
high.

#### H25 - 52-week-high proximity (N5): already in every momentum sleeve; now measured over a full year only

George & Hwang (2004) rank stocks on PTH = P / H, where H is the highest price over the past 12
months. The product already had this: `dist_from_52w_high` is 100 x (P / H - 1) on split-adjusted
closes over 252 sessions, which is the same order. It is 40% of the default momentum sleeve and of
every sector's (the `_TECH` sleeves), it is in the ranker's `proximity_high`, and the screener and
critic read it. Nothing new was added to the ranking.

**Fixed:** the value was reported from 200 sessions (the EMA200 gate), so a name with 200-251
sessions got a high over less than a year, labelled a 52-week high. It is now `None` under 252
sessions (`indicators.HIGH_52W_BARS`); every reader already handled `None`.

Tests (`test_week52_high.py`):
- the published ratio over exactly 252 sessions (a spike 253 sessions back is ignored, 252 back
  counts);
- 0 at the high, never positive;
- **refusal:** 251 sessions gives None, 252 gives a value; the EMA200 fields are unaffected;
- **null:** on random walks the mean rank IC with the next month's return is within 3 SE of 0
  (60 cross-sections of 50 walks).

**Real prices, 2026-10-07** (the same 187 names and 33 monthly periods as H24): mean rank IC of
P/H +0.029, sd 0.163, t +1.02, p 0.32, positive in 58% of months, about 166 names a period. Not
distinguishable from zero over 33 months.

#### H26 - Volatility-scaled momentum weight (N4): feeds rule 8 for the first time

`algo/vol_scaled_momentum.py`, after Barroso & Santa-Clara (2015) and Daniel & Moskowitz (2016).
The momentum sleeve's weight is multiplied by (the momentum factor's volatility over its available
history) / (its volatility over the last 126 sessions), clipped to [0.25, 2] (a policy bound), and
the weights are renormalised. This is `score_profile`'s rule 8, which until now nothing fed.

The factor is the one the sleeve bets on: every 21 sessions the names in the run are sorted by
their 63-session return, and the factor is the top third minus the bottom third, held for 21
sessions. A filtered query fetches only its own names, so the factor is the long-short **of that
set**, not of the market. It is noisy for a small set: a 14-name sector has 4 names a leg. It needs
at least 9 names and 252 days of factor returns, otherwise no scaling (`None`), and the panel says
so. The paper's fixed 12% target has no Indian equivalent, so the target is the factor's own
history. That target includes the recent half-year: tripling volatility for the last 126 sessions
gives about x0.67, not x0.33.

The trace carries `momentum_scaling` (multiplier, recent and target vol, factor days) and the
applied `sleeve_weights`. The "How this was ranked" panel draws the applied weights and states the
multiplier.

Tests:
- **null:** constant volatility gives a multiplier of 1.004 on average (sd 0.046, range
  0.93-1.14, 30 draws), never at a bound;
- tripled recent volatility gives under 0.8;
- refusal under a year of history or with too few names;
- the weights still sum to 1, momentum gives weight away and the other sleeves gain;
- through the app, applied momentum weight = declared x multiplier, renormalised.

**Real Yahoo, 2026-10-07.** The live history holds about 380 sessions, so 318 factor days, enough
with little margin. "top pharma stocks": x0.93 (recent vol 15.7% a year against 14.7%), momentum
0.35 -> 0.335, order unchanged. "top 10 chemical companies": x0.92, order unchanged, two scores move
by 0.1. Seen in the browser.

Across 4 years of real prices with the same 382-session window (the factor over the **whole**
187-name universe, not one sector), the multiplier ran 0.75-1.40 (median 1.07) over 28 months and
never hit a bound. The premise did not show up: the rank correlation between recent momentum
volatility and the size of the next month's momentum return was **-0.12** over 28 months, the wrong
sign and indistinguishable from zero. Twenty-eight months cannot test a crash-timing claim; this is
recorded so that nobody reads the scaling as proven here.

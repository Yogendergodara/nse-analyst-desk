# AlphaDesk — Algorithm Register

| | |
|---|---|
| **Date** | 2026-09-01 |
| **Purpose** | Every deterministic algorithm: implemented, missing, and why it matters here |
| **Method** | Codebase audit + literature review across 9 search rounds |
| **Scope** | NSE equities, swing/positional horizon, advisory-only |

---

## 0. Findings that changed my priorities

Research contradicted several assumptions I was working from. Worth stating before the list.

**1. My first pass missed India's derivatives and flow data entirely — the largest single omission.** NSE publishes **participant-wise open interest** daily, free, split across FII / DII / Pro / Client. India's F&O turnover dwarfs its cash market, which makes options-implied positioning *more* informative here than in most markets, not less. I had catalogued generic quant literature and skipped the data unique to the exchange we actually trade.

**2. Gross Profitability beats Piotroski in India.** I had ranked Piotroski top. Indian studies testing four quality indicators found **Gross Profitability first**, Grantham Quality second, Piotroski behind both. It is also one line of arithmetic.

**3. Cross-stock momentum carries a t-statistic of 10.03.** Data-driven lead-lag linkages generate **1.62% monthly alpha (t = 10.03)** — among the strongest results in anything I found, and explicitly *not* subsumed by factor momentum. I had not considered network effects at all.

**4. Residual momentum is *worse* than raw.** I assumed factor-neutralising momentum was an upgrade. Measured: raw 12-1 gives **8.3% p.a.**, residual **4.4%**. Stripping factor exposure removes return along with risk. Declined.

**5. Survivorship bias in Indian smallcaps overstates performance by 20–25%.** That is the entire apparent edge, and it independently validates the point-in-time index membership already built (D-10).

---

## 1. What is implemented

All 14 algorithms in the original spec, plus 6 upgrades added since.

| # | Algorithm | Module | Status |
|---|---|---|---|
| ALG-1 | Rule screener (liquidity, trend, momentum, surveillance) | `compute/screener.py` | ✅ |
| ALG-2 | Indicator engine (RSI, MACD, EMA, ADX, ATR, Bollinger, VWAP) | `compute/indicators.py` | ✅ |
| ALG-3 | Pattern detection (pivots, breakout, H&S, flags, squeeze) | `compute/patterns.py` | ✅ |
| ALG-4 | Regime classifier (breadth + VIX + index trend, majority vote) | `compute/regime.py` | 🟡 rule-based |
| ALG-5 | Factor model (momentum, quality, value, low-vol, growth) | `algo/factors.py` | 🟡 static weights; quality now gross-profitability-led |
| ALG-6 | ML ranker | `algo/ranker.py`, `algo/training.py` | ✅ three-way bake-off: logistic vs GBDT vs LambdaMART |
| ALG-7 | **GARCH(1,1)** with mean-reverting forecast | `algo/advanced.py` | ✅ |
| ALG-8 | Position sizing (risk budget, lot/tick, ADV, circuit band) | `services/execution.py` | ✅ |
| ALG-9 | Historical + parametric VaR/CVaR, stress scenarios | `algo/risk.py` | ✅ |
| ALG-10 | **Hierarchical clustering** for de-correlation | `algo/advanced.py` | ✅ |
| ALG-11 | **Isotonic calibration** (pool-adjacent-violators) | `algo/advanced.py` | ✅ |
| ALG-12 | Position health score | `algo/health.py` | ✅ |
| ALG-13 | Trigger engine, state-transition firing | `notify/triggers.py` | ✅ |
| ALG-14 | **Anomaly detection** (robust MAD z-scores) | `algo/advanced.py` | ✅ |
| — | Multi-timeframe trend agreement | `algo/advanced.py` | ✅ |
| — | India transaction costs (STT, stamp, GST, DP, impact) | `domain/constants.py` | ✅ |
| — | **Gap-through-stop** execution simulation | `services/execution.py` | ✅ |
| — | Beta-Binomial shrinkage on agent weights | `services/scoring.py` | ✅ |
| — | AUC significance testing (Hanley-McNeil) | `algo/mlops.py` | ✅ |
| — | PSI feature drift | `algo/mlops.py` | ✅ |
| — | **Gradient-boosted trees** (native + LightGBM bridge) | `algo/gbdt.py` | ✅ |
| — | **LambdaMART** learning-to-rank, NDCG@10 | `algo/ltr.py` | ✅ |
| — | **Information Coefficient framework** (rank IC, ICIR, decay, turnover, quantile spread) | `algo/ic.py` | ✅ |
| — | **Benjamini-Hochberg** multiple-testing correction | `algo/ic.py` | ✅ |
| — | **Gross profitability** (Novy-Marx) | `algo/factors.py` | ✅ |
| — | Piotroski F, Altman Z″, Beneish M, Sloan accruals, PEAD | `algo/forensics.py` | ✅ |
| — | **Hierarchical Risk Parity** portfolio sizing | `algo/portfolio.py` | ✅ |
| — | **Volatility targeting** (portfolio-level, never levered) | `algo/portfolio.py` | ✅ |
| — | **Cost-aware rebalancing** with a no-trade band | `algo/portfolio.py` | ✅ |
| — | **Amihud illiquidity** + cross-sectional percentile | `algo/signals.py` | ✅ |
| — | **Hurst exponent**, null-calibrated | `algo/signals.py` | ✅ |
| — | **Ornstein-Uhlenbeck half-life** | `algo/signals.py` | ✅ |
| — | **CUSUM change-point**, length-aware threshold | `algo/signals.py` | ✅ |
| — | **Factor momentum** (skip-a-period construction) | `algo/signals.py` | ✅ |
| — | **Sector-relative strength** (median peer) | `algo/signals.py` | ✅ |
| — | **Cross-stock momentum / lead-lag network**, FDR-corrected | `algo/leadlag.py` | ✅ |
| — | **Gaussian HMM regime** (Baum-Welch, adaptive state count) | `algo/regime_hmm.py` | ✅ |
| — | **Regime-conditional factor weights** | `algo/regime_hmm.py` | ✅ |
| — | **Black-Litterman** with conviction-as-view | `algo/views.py` | ✅ |
| — | **Kalman dynamic beta** | `algo/views.py` | ✅ |
| — | **Idiosyncratic volatility** | `algo/views.py` | ✅ |
| — | **PEAD**, wired to real earnings dates and SUE | `algo/forensics.py` + adapter | ✅ |

---

## 1a. Added 2026-09-02 — and what measuring them showed

Four items landed, chosen because each is useful *without* real data. The rest
of the 2025-26 research list was declined for the reason the caveat in §4
already gives, restated per item in §2a.

| Item | Why it was worth doing now |
|---|---|
| **IC framework** (`algo/ic.py`) | A measurement method, not a predictor. Needs no training set, no labels, no promotion ladder — just arithmetic. It is how you find out whether anything else here is better than chance. |
| **Gross profitability** (P0 #1) | Pure arithmetic on data already ingested. Best single quality metric in Indian studies. |
| **LambdaMART** (P1 #14) | The task genuinely *is* ranking. Enters the bake-off; wins only if it measures better. |
| **Forensic screens** (P0 #3–6) | Absolute rather than relative — a Beneish flag is informative without a backtest. |

### What the IC measured

The backtest now reports the IC of every factor it ranked on. On the current
synthetic feed, over 94–107 rebalances at a 10-day horizon:

| Factor | Rank IC | t | p | Survives FDR |
|---|---|---|---|---|
| momentum | −0.0718 | −1.79 | 0.077 | no |
| quality | +0.0225 | +0.51 | 0.611 | no |
| value | −0.0496 | −1.13 | 0.262 | no |
| low_vol | −0.0066 | −0.15 | 0.884 | no |
| growth | +0.0506 | +1.17 | 0.245 | no |
| composite | −0.0473 | −1.15 | 0.252 | no |
| **rank_probability** | **−0.0807** | **−2.02** | **0.045** | **no** |

**Nothing survives correction for multiple testing.** `rank_probability` is
"significant" at a naive 5% threshold and is not significant once you account
for having tested seven factors — which is exactly the case the correction
exists for, appearing on the first real run.

Two things follow, and they matter more than any of the numbers:

1. **The backtest's +1.4% alpha and the IC disagree.** A strategy can profit on
   a handful of lucky names while its ranking carries no cross-sectional
   information at all. Before this module there was no way to tell those apart,
   and the alpha number alone would have been read as evidence the factors work.

2. **The sign is not stable across runs.** A smaller universe gave
   `rank_probability` t = −3.89 (surviving correction); the larger one gives
   −2.02 (not surviving). That instability is itself the finding: at this sample
   size the estimate is not reliable enough to act on in either direction. The
   correct response is *not* to flip the signal — that would be fitting to
   synthetic noise, the precise error the whole architecture exists to prevent.

### A bug the IC found immediately

The backtester called `factors.compute` without fundamentals, so `quality`,
`value` and `growth` fell back to one default for every stock — constant,
therefore no ordering, therefore **three of the five sleeves had been
contributing nothing to every backtest ever run here.** The IC report showed
them as `nan`, which is how it surfaced. Fixed.


---

## 1b. Added 2026-09-02 (second pass) — Phase C and the signal set

**Phase C is done.** `algo/portfolio.py` closes what the register called the
biggest structural gap: there was no portfolio-level sizing at all. Every
position was sized alone — a risk budget, an ATR stop, a quantity — and nobody
asked what ten of them added up to. Ten names each risking 1% is not a 10%
budget if six are the same bet; per-position sizing cannot see that, because
correlation is a property of the *set*.

Measured on a live cycle: the book ran at **22.7% realised volatility and was
cut to 66% exposure** to reach the 15% target. That is risk control that simply
did not exist before.

### Two calibration failures worth recording

Both of these would have shipped as "implemented" and quietly produced noise.

**The Hurst exponent's textbook bands are inside its own estimation error.**
Simulating 200 pure random walks at n=400: the estimator has sd ≈ 0.069, so the
conventional 0.45/0.55 bands labelled **53% of random walks** as trending or
mean-reverting. The bands are now derived from the measured null and scale as
1.35/√n. False-signal rate: **53% → 8%**.

**The textbook CUSUM parameters false-alarmed on 59% of calm series.** h=5,
k=0.5 is tuned for *continuous monitoring*, where an in-control run length near
500 makes a periodic false alarm acceptable. Asking "did this 400-bar series
break" is a different question, and at those settings the answer is yes most of
the time. The threshold now scales with series length. False alarms: **59% → 3%**.

Both estimators still detect the real effects they are meant to: the
mean-reverting fixture is identified with a 2.6-day half-life, and an injected
regime break is caught with a statistic of 8.3.

The lesson is the same one twice: a published algorithm's *default parameters*
carry assumptions about how it will be used, and transplanting them without
re-deriving the null gives you a coin flip wearing a formula.


---

## 1c. Added 2026-09-02 (third pass) — the rest of P1/P2 that needs no feed

| Item | Module | Note |
|---|---|---|
| Cross-stock momentum (P1 #8) | `algo/leadlag.py` | The highest-evidence item on the list |
| PEAD wiring (P1 #11) | `algo/forensics.py` | Was computed and guaranteed to return zero |
| Gaussian HMM regime (P1 #13) | `algo/regime_hmm.py` | Probability + persistence, not a verdict |
| Regime-conditional weights (P2 #32) | `algo/regime_hmm.py` | Blended by probability, not switched |
| Black-Litterman (P2 #24) | `algo/views.py` | Unblocked now HRP exists |
| Kalman beta, IVOL (P2 #25, #29) | `algo/views.py` | |

### PEAD had been disabled by a default argument

`earnings_drift_signal` was correct and `run_forensics` called it — with
`sue=0.0`, always, because nothing supplied a surprise. The function then
returns strength 0.0 for every stock, so the entire post-earnings-drift effect
was computed, tested, and structurally incapable of producing a signal. Fixing
it needed an earnings feed (`adapter.earnings`) and a real SUE. Now 4 of 12
sampled names sit in a live drift window.

### Lead-lag is mostly a multiple-testing problem

Fifteen candidates give over 600 ordered pair-lag combinations. Testing all of
them and keeping what looks significant is how you find that Tuesday predicts
Wednesday in random numbers. Every pair goes through Benjamini-Hochberg before
it can carry weight. Verified both ways: a planted LEADER→FOLLOWER link at lag 1
is found, and **396 tests on pure noise produce zero surviving links**.

### The HMM refuses to name regimes it did not find

A three-state fit on a two-regime market puts the fattest 2% of days in a third
bucket. That is an outlier collector, not a regime, and acting on it would have
the desk switching posture on a handful of sessions. The occupancy check catches
it and `fit_best` steps down to the state count the data supports — recording
why the richer fit was rejected.

Fitting costs seconds, so it is cached on the last bar: two cycles on the same
data must not disagree about the regime, and refitting per cycle took stage 0
from 624ms to 3.8s.

### A calibration bug in my own Kalman filter

I set the observation variance to the stock's *total* variance rather than the
residual. That tells the filter every observation is as noisy as the whole move,
so it under-weights all of them: on a genuine 0.6 → 1.6 beta step it crawled to
1.13 after two hundred bars. With the residual variance and a calibrated process
variance it reaches 1.36.

The docstring also overclaimed. A rolling window converges *faster* on an abrupt
step, because it simply forgets the old regime. The filter's real advantages are
an estimate from the first observation, smooth updates, and a stability measure
a point estimate cannot carry. That is what it now says.


---

## 2. Missing — 32 algorithms, ranked

### P0 — critical, cheap, strong evidence

| # | Algorithm | Why it matters here | Evidence |
|---|---|---|---|
| **1** | **Gross Profitability** `(rev − COGS)/assets` | Best quality metric in Indian studies. Our `quality` factor is ROCE minus leverage — much cruder. | Novy-Marx; Indian quality studies rank it first |
| **2** | **Participant-wise Open Interest** (FII/DII/Pro/Client) | **NSE publishes this daily and free.** Institutional positioning is directly observable — no other market gives you this. We name FII/DII flows in the spec and model nothing. | NSE official dataset |
| **3** | **Beneish M-Score** | Earnings-manipulation screen. The Fundamental Analyst scores on ratios with no view on whether the accounts are honest — the wrong omission in Indian smallcaps. | Standard in Indian factor research |
| **4** | **Altman Z-Score** (emerging-market Z″) | Distress risk. The 1968 original was fitted on US manufacturers and misclassifies asset-light Indian firms. | EM variant designed for markets like India |
| **5** | **Piotroski F-Score** | Behind gross profitability in India but additive, and decomposes into signals an analyst can cite. | Extensively tested on NSE data |
| **6** | **Sloan accruals ratio** | Separates profit that was collected from profit that was booked. | Sloan 1996; among the most replicated results in accounting |
| ~~7~~ | ~~**Hierarchical Risk Parity**~~ **DONE** | We built the clustering half already. There is currently **no portfolio-level sizing at all** — only per-stock risk. HRP wins out-of-sample where mean-variance blows up. | López de Prado; Indian-market comparison |

### P1 — high value, moderate effort

| # | Algorithm | Note | Evidence |
|---|---|---|---|
| ~~8~~ | ~~**Cross-stock momentum**~~ **DONE** | Strongest single result found. Explicitly not subsumed by factor momentum or industry momentum. | **1.62% monthly alpha, t = 10.03** |
| **9** | **Put-Call Ratio + OI build-up** | Option-chain sentiment. India's F&O volume makes this more informative here than elsewhere. | NSE option chain |
| **10** | **Implied volatility skew** | How the market prices downside vs upside risk — a forward-looking measure our backward-looking GARCH cannot give. | Standard derivatives analytics |
| ~~11~~ | ~~**PEAD**~~ **DONE** | We ignore earnings dates entirely. Amplified by high idiosyncratic vol, low analyst coverage and illiquidity — a precise description of Indian midcaps. | Bernard & Thomas; extensive replication |
| **12** | **PEAD × 52-week-high interaction** | Investors under-react to good news near the 52-week high. We already compute `dist_from_52w_high`; the interaction is free. | Goh & Jeon |
| ~~13~~ | ~~**Gaussian HMM regime**~~ **DONE** | Probabilistic regime membership and transition persistence, replacing a hard 3-signal vote. Unsupervised, so harder to validate. | Widely used; K-means alternative collapses to 2 regimes |
| **14** | **Learning-to-Rank (LambdaMART)** | The task *is* ranking (best 10 of 50), not probability estimation. | **Sharpe 2.156 vs 0.265 for an MLP** |
| **15** | **Delivery percentage** | India-specific. Separates delivery-based accumulation from intraday churn — a genuine conviction signal. | NSE bhavcopy |
| ~~16~~ | ~~**Amihud illiquidity**~~ **DONE** `mean(|ret|/volume)` | The standard measure. Ours is a fitted constant over turnover. | Amihud 2002 |
| ~~17~~ | ~~**Volatility targeting**~~ **DONE** | Stabilise *portfolio* volatility rather than per-position risk. | Standard practice |
| ~~18~~ | ~~**Factor momentum**~~ **DONE** | Factors themselves trend. Distinct from price momentum. | Not subsumed by price momentum |
| ~~19~~ | ~~**CUSUM**~~ **DONE** | Complements HMM: detects a *break*, where HMM assigns a *state*. | Calibrated for dependent noise |
| ~~20~~ | ~~**Ornstein-Uhlenbeck half-life**~~ **DONE** | Quantifies mean-reversion speed — tells you whether momentum or reversion applies to this name. | Standard in stat-arb |

### P2 — worthwhile, lower certainty or higher cost

| # | Algorithm | Note |
|---|---|---|
| **21** | **FinBERT earnings-call tone** | **Significantly outperforms lexicons** on 25,000 calls. The Q&A section specifically has *incremental* power for PEAD. |
| **22** | **Loughran-McDonald dictionary** | Cheaper lexicon alternative; correlates r = 0.81 with FinBERT. Uncertainty language is the highest-weight negative category. |
| **23** | **Tone dispersion** (analyst vs executive) | Predicts cumulative abnormal returns around results. |
| ~~24~~ | ~~**Black-Litterman**~~ **DONE** | *Not an optimiser* — it produces better return estimates that feed one. Natural home for the Chief Agent's conviction, but needs HRP first. |
| ~~25~~ | ~~**Kalman dynamic beta**~~ **DONE** | Adaptive rather than fixed-window. |
| ~~26~~ | ~~**Cost-aware optimisation**~~ **DONE** | We *compute* costs but never *optimise against* them. A turnover penalty would stop rebalances that cannot clear their own costs. |
| ~~27~~ | ~~**Hurst exponent**~~ **DONE** | Trending vs mean-reverting classification — decides whether the momentum signal even applies. |
| ~~28~~ | ~~**Sector-relative strength**~~ **DONE** | We compare only to the index. |
| ~~29~~ | ~~**Idiosyncratic volatility**~~ **DONE** | Low-risk anomaly persisted across 2005–2014 *and* 2015–2024; IVOL-sorted portfolios strongest. |
| **30** | **Cointegration / pairs trading** | A different strategy class, not an upgrade to this one. Genuine but out of current scope. |
| **31** | **Mean-variance with Ledoit-Wolf shrinkage** | Only as a baseline to measure HRP against. |
| ~~32~~ | ~~**Regime-conditional weights**~~ **DONE** | Factor weights are static. Natural pairing with #13. |

### P3 — researched and declined

| Algorithm | Why not |
|---|---|
| **Residual momentum** | Measured worse than raw: 4.4% vs 8.3% p.a. |
| **Deep-learning factor models** | Reported Sharpe >2.0 — on 500–1000 engineered factors. We have ~1,000 labels at best. Would overfit spectacularly. |
| **Reinforcement learning** | No sequential decision problem: ranking a stock does not change the next state. |
| **Microstructure / order-flow alpha** | Needs tick data and co-location. Out of scope by design (spec D5). |
| **Supply-chain / customer momentum** | Real effect, but needs a supplier-customer graph nobody publishes for India. |
| **Alt-data (satellite, card spend)** | Vendor cost and licensing exposure. *Note: we already have news sentiment — materiality-weighted and time-decayed. What is absent is alt-data beyond headlines.* |

### 2a. The 2025-26 research list, item by item

Assessed on the same criterion as everything else: does it need labelled data
we do not have?

| Proposal | Verdict |
|---|---|
| **LightGBM / gradient-boosted trees** | **Done.** `algo/gbdt.py`, native implementation plus a LightGBM bridge. Enters a bake-off against the logistic on matched folds. |
| **LambdaMART for ranking** | **Done.** `algo/ltr.py`. NDCG@10 reported alongside AUC. |
| **Information Coefficient framework** | **Done.** The highest-value item on the list, and the only one that works on limited data — because it measures rather than predicts. |
| **Hybrid LSTM + LightGBM/CatBoost** | **Declined.** An LSTM needs sequence-level supervision across thousands of labelled episodes. We have ~1,000 labels, all synthetic. The hybrid inherits the LSTM's data requirement without inheriting the tree's robustness. |
| **Transformer time-series models** | **Declined**, on the same grounds the source itself gives: "need much more data than your ~1,000 labels". |
| **Multi-agent alpha mining** (AlphaCrafter, AlphaAgent, R&D-Agent-Quant) | **Declined, and not only for data volume.** These search the data for factor formulas. That directly contradicts STAT-4 — factors fixed in advance from published literature, *not* searched over the data — which exists precisely because searching produces factors that backtest beautifully and predict nothing. Run against a synthetic feed it would discover the mock's random number generator. |
| **Genetic programming for alpha mining** | **Declined**, same reason. It is the same procedure with a different search algorithm, and the multiple-testing burden is enormous and rarely accounted for. |

The IC framework is worth the emphasis: it is the one item on that list that
makes the others *evaluable*. Adding alpha-mining without it would produce
factors nobody could check.


---

## 3. Recommended order

**Phase A — forensics + gross profitability (1 week).** Items 1, 3, 4, 5, 6. Pure arithmetic on data we already ingest. Closes the largest real gap: the Fundamental Analyst has no view on whether the accounts are honest. Wire as a hard veto only where **two independent screens agree** — each has a material false-positive rate alone.

**Phase B — India-specific flow and derivatives (1 week).** Items 2, 9, 10, 15. This is the most *differentiated* work available: participant-wise OI and delivery percentage are published free by NSE and are not in any generic quant stack. Needs the real data feed.

**Phase C — portfolio construction. ✅ DONE 2026-09-02.** Items 7, 17, 26 in `algo/portfolio.py`, wired into the cycle as stage 5.

**Phase D — signals. ✅ DONE 2026-09-02.** Items 8, 11, 16, 18, 20, 27, 28 across `algo/leadlag.py` and `algo/signals.py`. Item 12 (PEAD × 52-week-high interaction) remains.

**Phase E — model upgrades. ✅ DONE 2026-09-02.** Items 13, 14, 19, 32. The caveat stands in full: both the HMM and LambdaMART need real labelled history before anything they say can be validated.

---

## 4. The caveat that governs all of it

Every result quoted here was measured on real market data. **None of it has been measured on ours, because ours is synthetic.**

The literature is also consistent that these effects are **eroding** — momentum is "still present but getting weaker" — and that transaction costs decide whether an edge survives execution. We model Indian costs properly and now model gap-through-stop honestly, which is why the backtest reports negative alpha rather than the +37.7% it claimed before that fix.

Adding thirty algorithms to a system that has never seen a real tick produces a more sophisticated way of measuring nothing.

**Phase A is worth doing now** — forensic screens are *absolute* rather than relative, so a Beneish flag is informative without a backtest. **Phase B is the highest-value work available but requires the real feed.** Phases C–E should wait for real data.

---

## Sources

**Portfolio construction**
- [A Comparative Analysis of Portfolio Optimization: Mean-Variance, HRP and RL on the Indian Stock Market](https://arxiv.org/abs/2305.17523)
- [Portfolio Construction Matters](https://arxiv.org/pdf/1810.08384)
- [From Classical Optimization to Bayesian Integration](https://arxiv.org/html/2605.29413v1)
- [Black-Litterman Model — definition and limitations](https://www.fe.training/free-resources/portfolio-management/black-litterman-model/)

**Ranking and ML**
- [Building Cross-Sectional Systematic Strategies By Learning to Rank](https://arxiv.org/pdf/2012.07149) — LambdaMART Sharpe 2.156
- [LambdaRankIC: Directly Optimizing Rank IC](https://arxiv.org/html/2605.00501v1)

**Regime detection**
- [Market Regime Detection Using Hidden Markov Models](https://questdb.com/glossary/market-regime-detection-using-hidden-markov-models/)
- [Hidden Markov Models for Regime Detection](https://www.quantstart.com/articles/hidden-markov-models-for-regime-detection-using-r/)

**Anomalies**
- [A review of the Post-Earnings-Announcement Drift](https://www.sciencedirect.com/science/article/pii/S2214635020303750)
- [PEAD and the 52-week high](https://www.sciencedirect.com/science/article/abs/pii/S0927538X1730094X)
- [Cross-stock momentum and factor momentum](https://www.sciencedirect.com/science/article/abs/pii/S0304405X23001563) — 1.62%/month, t = 10.03
- [Factor-Driven Lead-Lag Effects and Factor Momentum](https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2021-Leeds/papers/EFMA%202021_stage-2049_question-Full%20Paper_id-411.pdf)
- [Residual Momentum Factor](https://quantpedia.com/strategies/residual-momentum-factor) — 4.4% vs 8.3%
- [Momentum: 30 years after Jegadeesh and Titman](https://link.springer.com/article/10.1007/s11408-022-00417-8)
- [Low-risk anomalies 2005–2024](https://www.tandfonline.com/doi/full/10.1080/00036846.2025.2497563)

**India-specific**
- [Participant-Wise Open Interest on NSE: Client, DII, FII and Pro](https://stockmojo.in/learn/participant-wise-open-interest/)
- [Open Interest in Indian F&O](https://www.sahi.com/blogs/open-interest-complete-guide-meaning-and-analysis)
- [Quality investing in the Indian stock market](https://www.researchgate.net/publication/322218435_Quality_investing_in_the_Indian_stock_market)
- [Evaluating the Piotroski F-Score](https://internationalpubls.com/index.php/cana/article/download/6028/3392/10741)
- [Survivorship Bias in NIFTY Smallcap 250](https://arxiv.org/pdf/2603.19380) — 20–25% overstatement

**NLP**
- [Measuring Financial Tone in Earnings Calls: FinBERT evaluation](http://arno.uvt.nl/show.cgi?fid=157347)
- [Earnings conference calls and stock returns: textual tone](https://www.sciencedirect.com/science/article/abs/pii/S0378426611002901)

**Statistical arbitrage**
- [A Survey of Statistical Arbitrage](https://www.wne.uw.edu.pl/download_file/6095/0)
- [Evaluation of Dynamic Cointegration-Based Pairs Trading](https://arxiv.org/pdf/2109.10662/1000)

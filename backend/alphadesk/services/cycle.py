"""The analysis cycle — the spine of the product.

    500 --rule screen--> 50 --factor+ML rank--> 15 --5 analysts--> Chief --> Top 10
         < 2s, no LLM        < 50ms, no LLM        < 3s            < 1s

Every stage is timed and reported, so the latency budget is observable rather
than aspirational.
"""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
import time
import uuid
import weakref
from datetime import date, datetime, timezone

import pandas as pd

from alphadesk.adapters.universe import name_of, sector_of
from alphadesk.agents.chief import algo_narrative, fuse, write_narrative
from alphadesk.agents.contracts import dossier_to_facts
from alphadesk.agents.critic import critique
from alphadesk.agents.orchestrator import fan_out
from alphadesk.algo import advanced, evidence, factors, portfolio as pf
from alphadesk.algo import dividend as dividend_mod
from alphadesk.algo import forensics as forensics_mod
from alphadesk.algo import leadlag as ll_mod
from alphadesk.algo import new_listing as new_listing_mod
from alphadesk.algo import presets as presets_mod
from alphadesk.algo import profiles as profiles_mod
from alphadesk.algo import qmj as qmj_mod
from alphadesk.algo import vol_scaled_momentum as vsm_mod
from alphadesk.algo import size_profiles as size_profiles_mod
from alphadesk.algo import technical_tilts as technical_tilts_mod
from alphadesk.algo import turnaround as turnaround_mod
from alphadesk.algo import publication, ranker, regime_hmm as hmm_mod
from alphadesk.algo import signals as sig_mod
from alphadesk.algo import risk as riskmod
from alphadesk.algo import views as views_mod
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.domain.constants import IST, calendar_status
from alphadesk.data import lifecycle
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import patterns as pat_mod
from alphadesk.compute import regime as regime_mod
from alphadesk.compute import screener
from alphadesk.config import settings
from alphadesk.domain.types import (
    Action,
    CycleResult,
    Fact,
    IndicatorSet,
    Pattern,
    Recommendation,
    ScripStatus,
)
from alphadesk.services import replay

log = logging.getLogger(__name__)

# One desk-wide stop. Sticky by design: it stays engaged until a human clears
# it, so a metric ticking back over the line cannot quietly resume publishing.
KILL_SWITCH = publication.KillSwitch()

# Populated from the venue master at startup. Empty means "we know nothing about
# listing status", which is treated as permissive - refusing the whole universe
# because a reference feed is missing would be its own outage.
TRADABILITY: lifecycle.TradabilityService | None = None


def set_tradability(service: lifecycle.TradabilityService | None) -> None:
    """Install the venue master. Called at startup, and by tests."""
    global TRADABILITY
    TRADABILITY = service


# Market breadth - the share of the WHOLE universe trading above its 200-day average - one per adapter
# per trading day. A regime is a statement about the market; counting breadth over a query's own
# names let a list of falling stocks declare the market RISK_OFF for that answer.
MARKET_BREADTH_TTL_SECONDS = 3600.0
_MARKET_BREADTH: "weakref.WeakKeyDictionary[object, tuple[str, float, float | None, str]]" = (
    weakref.WeakKeyDictionary())
BREADTH_MIN_BARS = 210          # the same history rule the main run applied before


def reset_market_breadth() -> None:
    _MARKET_BREADTH.clear()


async def market_breadth(adapter, now: datetime | None = None) -> tuple[float | None, str]:
    """(percent of measurable universe names above their 200-day EMA, how it was counted).

    `None` when no name has enough history - an unmeasured breadth, never 0%."""
    now = now or datetime.now(timezone.utc)
    day = now.astimezone(IST).date().isoformat()
    hit = _MARKET_BREADTH.get(adapter)
    if hit and hit[0] == day and time.monotonic() - hit[1] < MARKET_BREADTH_TTL_SECONDS:
        return hit[2], hit[3]

    symbols = [u["symbol"] for u in adapter.universe()]
    if TRADABILITY is not None:
        symbols = [s for s in symbols if TRADABILITY.check(s, now)[0]]
    if hasattr(adapter, "prefetch_history"):
        await asyncio.to_thread(adapter.prefetch_history, symbols, 400)
    # Dividend-only actions (factor 1.0) cannot move a price, so an adapter that declares it is read
    # directly; otherwise every name goes through the adjusted path like the rest of the cycle.
    direct = getattr(adapter, "CORPORATE_ACTIONS_ADJUST_PRICES", True) is False

    def one(symbol: str):
        return adapter.history(symbol, 400) if direct else ca_mod.adjusted_history(adapter, symbol, 400)[0]

    frames = await asyncio.gather(*[asyncio.to_thread(one, s) for s in symbols],
                                  return_exceptions=True)
    above = measured = 0
    for frame in frames:
        if isinstance(frame, BaseException) or frame is None or len(frame) < BREADTH_MIN_BARS:
            continue
        close = frame["close"]
        measured += 1
        above += float(close.iloc[-1]) > float(ind_mod.ema(close, 200).iloc[-1])
    breadth = 100.0 * above / measured if measured else None
    basis = f"{measured} names, whole universe"
    _MARKET_BREADTH[adapter] = (day, time.monotonic(), breadth, basis)
    return breadth, basis


EXPECTED_BARS = 400            # the history every name is asked for


def expected_sessions(bench: pd.Series, listed: date | None) -> int:
    """Sessions a name could have in the fetched window: the benchmark's own sessions on or after
    its listing date (real sessions, so holidays in years the calendar does not hold are right),
    or the full window when the listing date is unknown or older than the window."""
    if listed is None:
        return EXPECTED_BARS
    if not isinstance(listed, date):
        raise TypeError("listing date must be a date")
    days = pd.Index([ts.date() for ts in bench.index])
    since = int((days >= listed).sum())
    return EXPECTED_BARS if since >= len(days) else max(since, 1)


class Stopwatch:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._t = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.timings[name] = round((now - self._t) * 1000, 1)
        self._t = now


MAX_LISTED_UNAVAILABLE = 50

# Bounds the earnings fetch: enough to overlap network latency, few enough not to get a
# vendor to rate-limit us (the same figure the yfinance stream uses).
EARNINGS_CONCURRENCY = 10


async def fetch_earnings(adapter, symbols: list[str]) -> dict[str, dict]:
    """Earnings reports for `symbols`, fetched concurrently and off the event loop.

    This was a plain loop of blocking calls inside an async function: 44 s for 50
    symbols on real data (S-3), with every other request stalled behind it. A symbol
    that fails is logged and skipped; an empty report (the vendor had nothing) is
    omitted rather than stored as a measurement.
    """
    if not hasattr(adapter, "earnings"):
        return {}

    gate = asyncio.Semaphore(EARNINGS_CONCURRENCY)

    async def one(symbol: str):
        async with gate:
            try:
                return await asyncio.to_thread(adapter.earnings, symbol)
            except Exception as exc:
                log.warning("earnings unavailable for %s: %s", symbol, exc)
                return None

    reports = await asyncio.gather(*[one(s) for s in symbols])
    return {s: r for s, r in zip(symbols, reports) if r}


def _unavailable_summary(rows: list[dict], considered: int) -> dict:
    return {
        "count": len(rows), "considered": considered,
        "symbols": rows[:MAX_LISTED_UNAVAILABLE],
        "truncated": len(rows) > MAX_LISTED_UNAVAILABLE,
    }


def _data_unavailable(run_id, started, sw, universe_size, rows, considered, reason) -> CycleResult:
    """The cycle's answer when the feed, not the market, is the problem."""
    return CycleResult(
        run_id=run_id, started_at=started, finished_at=datetime.now(timezone.utc),
        regime=None, universe_size=universe_size, screened=0, ranked=0, picks=[],
        degraded=True, degraded_reason=reason, stage_timings_ms=sw.timings,
        agent_stats={"data_unavailable": _unavailable_summary(rows, considered)},
    )


def _research_facts(dossier, horizon: str) -> tuple[list[Fact], str | None]:
    """A dossier's cited claims as evidence facts, or the reason it was not used.

    Refuses rather than widens: an expired dossier, one too old for the horizon
    (R-7), or one with no cited claim contributes nothing, and the reason is
    reported on the cycle result instead of vanishing.

    Note the limit: these facts are prose for the LLM analysts to reason over. The
    score is arithmetic (`algo_verdict`), so with the LLM layer off or failing a
    dossier changes no recommendation.
    """
    now = datetime.now(timezone.utc)
    if dossier.is_stale:
        return [], f"dossier expired {dossier.expires_at.date().isoformat()}"
    conflict = publication.dossier_freshness_conflict(horizon, (now - dossier.generated_at).days)
    if conflict:
        return [], conflict

    facts = [
        Fact(id=f["id"], metric=f["metric"], value=f["value"], src=f["src"],
             as_of=dossier.generated_at)
        for f in dossier_to_facts(dossier)
    ]
    return (facts, None) if facts else ([], "dossier has no cited claims")


async def run_cycle(
    adapter, horizon: str = "swing", on_progress=None, store=None,
    symbols: list[str] | None = None, dossiers: dict | None = None,
    candidate_limit: int | None = None,
    pipeline=None, tags: dict[str, list[str]] | None = None,
) -> CycleResult:
    """The four-stage funnel.

    `symbols` restricts it to a subset — a themed request such as "pharma with
    low debt". Everything downstream is unchanged: the same screen, the same
    ranking, the same gates. The only difference is which names go in, which is
    exactly the right seam for this. Nothing about the scoring is special-cased
    for a theme, so a themed Top 10 is as trustworthy as the main one, and no
    more.
    """
    run_id = str(uuid.uuid4())
    started = datetime.now(timezone.utc)
    sw = Stopwatch()

    # Fail loudly, not quietly: without this year's holiday list, "is the market open" and
    # "is this bar stale" are guesses, and every gate downstream would rest on them.
    calendar = calendar_status(started)
    if not calendar["today_covered"]:
        log.error(calendar["warning"])
        return CycleResult(
            run_id=run_id, started_at=started, finished_at=datetime.now(timezone.utc),
            regime=None, universe_size=0, screened=0, ranked=0, picks=[],
            degraded=True,
            degraded_reason="trading calendar has no holiday data for this year: " + calendar["warning"],
            stage_timings_ms=sw.timings, agent_stats={"calendar": calendar},
        )

    universe = adapter.universe()
    if symbols:
        # Intersect rather than trust: a caller-supplied list must never be
        # able to introduce a symbol the adapter does not actually cover.
        wanted = {s.upper() for s in symbols}
        universe = [u for u in universe if u["symbol"].upper() in wanted]

    symbols = [u["symbol"] for u in universe]

    # ---------------------------------------------------------- stage 0: market state
    try:
        index_df, vix = await asyncio.gather(
            asyncio.to_thread(adapter.index_history, 400),
            asyncio.to_thread(adapter.vix),
        )
    except Exception as exc:
        log.error("benchmark data unavailable: %s", exc)
        return _data_unavailable(
            run_id, started, sw, len(symbols), [], 0,
            f"data unavailable: benchmark index could not be read ({exc})",
        )

    histories: dict[str, pd.DataFrame] = {}
    indicator_sets: dict[str, IndicatorSet] = {}
    bench = index_df["close"]

    completeness: dict[str, float] = {}
    ca_warnings: dict[str, list[dict]] = {}
    untradeable: list[dict] = []

    # D-12: a suspended or delisted scrip must not reach the screener. Its
    # last price is a historical artefact, not something you could trade at.
    tradable_symbols: list[str] = []
    for symbol in symbols:
        if TRADABILITY is not None:
            ok, why = TRADABILITY.check(symbol, started)
            if not ok:
                untradeable.append({"symbol": symbol, "reason": why})
                continue
        tradable_symbols.append(symbol)

    # D-6/D-7: an unadjusted split reads as a -50% day. Every indicator built
    # on that series - momentum, drawdown, the 200-day average - is then
    # wrong, and wrong in the direction that makes the stock look like a
    # crash. `adjusted_history` is the one path to this data; the backtest
    # engine goes through it too (GAPS B-6), so a strategy cannot be
    # validated against a series the live cycle would never actually see.
    #
    # Each call is a real adapter round-trip - for the live (yfinance)
    # adapter, up to ~500 blocking network requests. Run sequentially on the
    # event loop thread, that alone used to freeze the whole process for the
    # length of every cycle, one symbol at a time - and this is the spine
    # every recommendation goes through. Concurrent and off-thread instead:
    # a real reduction in wall-clock time, not just a relocation of the block.
    # S-7: warm the history cache with batched downloads first (~10 requests, not ~500). Adapters
    # without a batch path (the mock) simply lack the method; a name the batch loses is fetched
    # singly by the calls below.
    if hasattr(adapter, "prefetch_history"):
        await asyncio.to_thread(adapter.prefetch_history, tradable_symbols, 400)

    fetched = await asyncio.gather(
        *[
            asyncio.to_thread(lambda symbol=symbol: ca_mod.adjusted_history(adapter, symbol, 400))
            for symbol in tradable_symbols
        ],
        return_exceptions=True,
    )

    # R-5: a symbol that cannot be read is *reported*, never silently dropped.
    data_unavailable: list[dict] = []
    # The minimum history is 210 bars because the 200-day average needs 200. A query that is about
    # recent listings lowers it (never below what the indicators need); everything else keeps 210.
    min_bars = (pipeline.min_history_bars if pipeline is not None and pipeline.min_history_bars
                else 210)

    for symbol, outcome in zip(tradable_symbols, fetched):
        if isinstance(outcome, BaseException):
            data_unavailable.append({"symbol": symbol, "reason": f"fetch failed: {outcome}"})
            continue
        df, _ = outcome
        if len(df) < min_bars:
            data_unavailable.append(
                {"symbol": symbol, "reason": f"{len(df)} bars of history, need {min_bars}"}
            )
            continue

        suspects = ca_mod.detect_unadjusted_action(df)
        if suspects:
            ca_warnings[symbol] = suspects
            log.warning(
                "%s: %d unexplained drop(s) that look like unadjusted actions",
                symbol, len(suspects),
            )

        # Completeness = bars held / sessions that could exist. Sessions before a company LISTED
        # could not exist; with a stated listing date they are not counted as missing (P-7 found
        # every listing under 400 sessions withheld as "incomplete"). No date: the fixed 400.
        listed = None
        if len(df) < EXPECTED_BARS and hasattr(adapter, "listing_date"):
            try:
                listed = adapter.listing_date(symbol)
            except Exception:
                listed = None
        expected = expected_sessions(bench, listed)
        completeness[symbol] = min(1.0, len(df) / expected)

        aligned = bench.reindex(df.index).ffill().bfill()
        enriched = ind_mod.compute_all(df, aligned)
        histories[symbol] = enriched
        indicator_sets[symbol] = ind_mod.latest_indicator_set(symbol, enriched)

    if untradeable:
        log.info("%d symbols excluded as untradeable", len(untradeable))

    # R-5: classifying the market from what is left of a broken feed reports the
    # outage as a view. An empty universe measures as breadth 0% - a bearish
    # regime nobody observed - and the run then ends "no symbol passed the
    # screen", which reads as the market having nothing to offer.
    coverage = len(indicator_sets) / len(tradable_symbols) if tradable_symbols else 0.0
    if not indicator_sets or coverage < settings.min_data_coverage:
        return _data_unavailable(
            run_id, started, sw, len(symbols), data_unavailable, len(tradable_symbols),
            f"data unavailable: usable history for {len(indicator_sets)} of "
            f"{len(tradable_symbols)} symbols (need {settings.min_data_coverage:.0%})",
        )

    breadth, breadth_basis = await market_breadth(adapter, started)
    market_regime, regime_detail = regime_mod.classify(index_df, breadth, vix)
    regime_detail["breadth_basis"] = breadth_basis

    # The rule vote decides; the HMM says how confident that call is and how
    # long the state usually lasts. Reported alongside rather than replacing it:
    # the vote is auditable and the HMM is unsupervised, and swapping a
    # transparent rule for an unvalidated fit is not an upgrade.
    regime_model = hmm_mod.fit_cached(index_df["close"].pct_change().dropna())
    if regime_model.usable:
        regime_detail["hmm"] = regime_model.to_dict()
        log.info(
            "regime: rules say %s, hmm says %s",
            market_regime.value, regime_model.current(),
        )
    sw.lap("market_state")

    # ---------------------------------------------------------- stage 1: rule screen
    status_symbols = list(indicator_sets)
    status_results = await asyncio.gather(
        *[asyncio.to_thread(adapter.scrip_status, s) for s in status_symbols]
    )
    statuses: dict[str, ScripStatus] = dict(zip(status_symbols, status_results))
    # Stage limits scale with the universe. On a 20-name theme the standard
    # 50/15 caps let everything through, so the "funnel" would be a pass-through
    # and the Top 10 would be the whole list in an order.
    # Candidate mode (P-9): the caller already chose WHICH names (a filter over the real
    # universe) and wants all of them ranked. Only hard rules may remove a name; the funnel
    # limits below were written for a 500-name universe and would cut a sector to a handful.
    candidate_mode = candidate_limit is not None
    if candidate_mode:
        screen_limit = len(indicator_sets)
        rank_limit = candidate_limit
    else:
        screen_limit = min(settings.screen_output, max(10, len(indicator_sets) // 2))
        rank_limit = min(settings.rank_output, max(5, screen_limit // 3))

    screen_notes: dict[str, list[str]] = {}
    screened, rejections = screener.screen(
        indicator_sets, statuses, market_regime, limit=screen_limit,
        data_rules_only=candidate_mode, notes=screen_notes,
    )
    sw.lap("stage1_screen")

    unranked: list[dict] = []
    if candidate_mode:
        unranked = (
            [{"symbol": s, "reason": why, "stage": "data"} for s, why in rejections.items()]
            + [{"symbol": r["symbol"], "reason": r["reason"], "stage": "data"} for r in data_unavailable]
            + [{"symbol": r["symbol"], "reason": r["reason"], "stage": "data"} for r in untradeable]
        )

    if not screened:
        return CycleResult(
            run_id=run_id, started_at=started, finished_at=datetime.now(timezone.utc),
            regime=market_regime, universe_size=len(symbols), screened=0, ranked=0, picks=[],
            degraded=True, degraded_reason="no symbol passed the screen",
            stage_timings_ms=sw.timings, unranked=unranked,
        )

    # ---------------------------------------------------------- stage 2: algo ranking
    screened_symbols = [c.symbol for c in screened]
    fundamentals_results = await asyncio.gather(
        *[asyncio.to_thread(adapter.fundamentals, s) for s in screened_symbols]
    )
    fundamentals = dict(zip(screened_symbols, fundamentals_results))
    sectors = {s: sector_of(s) for s in screened_symbols}

    # Full statements where the vendor has them. The forensic screens run
    # inside `compute`, scaling the quality sleeve: a high ROCE reported by a
    # company manufacturing its earnings is not the same signal as one backed
    # by cash.
    if hasattr(adapter, "financials"):
        statements_results = await asyncio.gather(
            *[asyncio.to_thread(adapter.financials, s) for s in screened_symbols]
        )
        statements = dict(zip(screened_symbols, statements_results))
    else:
        statements = {s: {} for s in screened_symbols}
    financials = {s: f["current"] for s, f in statements.items() if f.get("current")}
    prior_financials = {s: f["previous"] for s, f in statements.items() if f.get("previous")}
    # A third year, where the vendor has one: an F-score CHANGE needs it (turnaround, H17).
    earlier_financials = {s: f["earlier"] for s, f in statements.items() if f.get("earlier")}
    results_dates = {
        s: f["results_date"] for s, f in statements.items() if f.get("results_date")
    }

    factor_scores = factors.compute(
        {s: indicator_sets[s] for s in screened_symbols}, sectors, fundamentals,
        financials=financials, prior_financials=prior_financials,
    )

    # PEAD needs a magnitude, not just a date. SUE measures the surprise in
    # the company's own historical standard deviations, which is the only way
    # a Rs 2 beat is comparable across a steady utility and a volatile smallcap.
    earnings = await fetch_earnings(adapter, screened_symbols)
    surprises: dict[str, float] = {}      # only symbols where SUE was measurable
    for symbol in screened_symbols:       # original order, whatever order the fetches finished in
        report = earnings.get(symbol)
        if not report:
            continue
        sue = forensics_mod.standardised_unexpected_earnings(
            report.get("actual"), report.get("expected"),
            report.get("surprise_history", []),
        )
        if sue is not None:
            surprises[symbol] = sue
        if report.get("results_date"):
            results_dates[symbol] = report["results_date"]

    forensics = factors.forensic_screen(
        screened_symbols, financials, prior_financials, results_dates, surprises
    )
    accounting_vetoes = factors.forensic_vetoes(forensics)
    if accounting_vetoes:
        log.info("accounting veto on %d symbols", len(accounting_vetoes))
    pattern_map: dict[str, list[Pattern]] = {
        s: pat_mod.detect(histories[s]) for s in screened_symbols
    }
    anomaly_map = {s: advanced.detect_anomalies(histories[s]) for s in screened_symbols}

    # Character and liquidity. These decide how the other numbers should be
    # read: a momentum reading on a mean-reverting name points the wrong way,
    # and a target price nobody can trade at is not a target.
    character_map: dict[str, dict] = {}
    illiquidity: dict[str, float | None] = {}
    for symbol in screened_symbols:
        frame = histories[symbol]
        try:
            character_map[symbol] = sig_mod.describe(frame["close"], frame.get("volume"))
            illiquidity[symbol] = character_map[symbol].get("amihud")
        except Exception as exc:
            log.warning("character measures failed for %s: %s", symbol, exc)
            character_map[symbol] = {}
            illiquidity[symbol] = None

    # The raw Amihud number means nothing alone; the rank within today's
    # universe does.
    for symbol, percentile in sig_mod.illiquidity_percentile(illiquidity).items():
        if symbol in character_map:
            character_map[symbol]["illiquidity_percentile"] = percentile
    # Under a profile (H7) the list is ordered by the PROFILE score, so every eligible name must be
    # scored before anything is cut to the candidate limit: taking the ranker's top 30 first would
    # hand the profile the ranker's choice of who is even considered.
    # Illiquidity percentile on a 0-100 scale, from MEASURED names only: the signals helper would
    # hand an unmeasured name an invented 0.5, which would pass a liquidity rule it never faced.
    illiq_pct: dict[str, float] = {}
    if candidate_mode and pipeline is not None and (pipeline.size_band or pipeline.preset):
        measured = {s: v for s, v in illiquidity.items() if v is not None and math.isfinite(v)}
        if len(measured) >= 2:
            illiq_pct = {s: 100.0 * p for s, p in sig_mod.illiquidity_percentile(measured).items()}

    # Preset eligibility (H8). A name that fails a rule, or whose rule cannot be checked, is left
    # out of the list and reported with the reason - every name listed meets every rule.
    preset_excluded: dict[str, str] = {}
    # A preset's rules apply when it is primary OR secondary (§7.2: "safe dividend stocks" is ranked
    # by the beginner profile and must still be dividend payers).
    rules = (tuple(pipeline.eligibility) + tuple(pipeline.secondary_eligibility)
             if candidate_mode and pipeline is not None else ())
    # Under the beginner rules every name listed must pass EVERY deterministic safety check (P-5):
    # a name a check rejects, or could not check, is left out and reported - never shown as AVOID.
    beginner_active = bool(candidate_mode and pipeline is not None and (
        pipeline.preset == presets_mod.BEGINNER.id or any(r.startswith("beginner.") for r in rules)))
    if beginner_active:
        # Surveillance / circuit blocks were already removed by the screener for every query; under
        # the beginner rules they are reported in the safety section rather than as a data issue.
        for u in unranked:
            if u["symbol"] in rejections and u["stage"] == "data":
                u.update({"stage": "safety", "safety": True, "kind": "failed",
                          "checks": ["surveillance / circuit"]})
    beginner_kinds: dict[str, tuple[str, list[str]]] = {}
    if beginner_active:
        bench_returns = bench.pct_change()
        vols: dict[str, float | None] = {}
        for s in screened_symbols:
            close = histories[s]["close"]
            # forecast_volatility answers 0.0 for a short series; that is "not measured", not calm.
            vols[s] = riskmod.forecast_volatility(close.tail(120)) if len(close) >= 60 else None
        known = sorted(v for v in vols.values() if v is not None)
        median = statistics.median(known) if known else None
        for s in screened_symbols:
            path = views_mod.kalman_beta(histories[s]["close"].pct_change(), bench_returns)
            report = forensics.get(s)
            verdict = presets_mod.beginner_check({
                "forecast_vol": vols[s], "vol_median": median,
                "illiquidity_percentile": illiq_pct.get(s),
                "beta": None if path is None else path.latest_beta,
                "altman_measured": report is not None and report.z_score is not None,
                "altman_distressed": bool(report is not None and report.z_score is not None
                                          and report.z_score.distressed),
                "beneish_measured": report is not None and report.m_score is not None,
                "beneish_m": None if report is None or report.m_score is None else report.m_score.m,
            })
            if verdict.status != "pass":
                preset_excluded[s] = "not beginner-safe: " + "; ".join(verdict.reasons)
                beginner_kinds[s] = ("failed" if verdict.status == "fail" else "could_not_check",
                                     list(verdict.rules))
        unranked += [{"symbol": s, "reason": why, "stage": "preset", "rule": "not beginner-safe",
                      "safety": True, "kind": beginner_kinds[s][0], "checks": beginner_kinds[s][1]}
                     for s, why in preset_excluded.items()]

    # Dividend eligibility and features (H10), from the adapter's dividend SERIES. Every name here
    # has prices, so an empty record is a confirmed "pays nothing"; a record the feed could not give
    # is "dividend history unavailable" - excluded, never ranked as a zero yield.
    dividend_rows: dict[str, dict[str, float | None]] = {}
    dividend_flags: dict[str, list[str]] = {}
    if dividend_mod.ELIGIBILITY_RULE in rules:
        source = getattr(adapter, "dividends", None)

        def _payments(symbol: str):
            if source is None:
                return None
            try:
                return source(symbol)
            except Exception as exc:                  # unknown, not "pays nothing"
                log.info("dividends unavailable for %s: %s", symbol, exc)
                return None

        fetched_dividends = await asyncio.gather(
            *[asyncio.to_thread(_payments, s) for s in screened_symbols])
        loss_payers: list[str] = []
        for s, payments in zip(screened_symbols, fetched_dividends):
            close = histories[s]["close"]
            as_of = close.index[-1].date()
            record = dividend_mod.record(payments, has_prices=len(close) > 0)
            verdict = dividend_mod.dividend_check(record, as_of)
            if verdict.status != "pass":
                if s not in preset_excluded:
                    preset_excluded[s] = verdict.reasons[0]
                    unranked.append({"symbol": s, "reason": verdict.reasons[0], "stage": "preset",
                                     "rule": dividend_mod.category(verdict)})
                continue
            if s in preset_excluded:
                continue
            dividend_rows[s] = dividend_mod.dividend_features(
                record, as_of, float(close.iloc[-1]), financials.get(s))
            if dividend_mod.pays_on_a_loss(record, as_of, financials.get(s)):
                loss_payers.append(s)
        dividend_flags = dividend_mod.row_flags(dividend_rows, loss_payers)

    # Turnaround eligibility (H17): measured improvement in the accounts, or excluded with why.
    if candidate_mode and pipeline is not None and pipeline.preset == turnaround_mod.TURNAROUND.id:
        for s in screened_symbols:
            verdict = turnaround_mod.turnaround_check(
                financials.get(s), prior_financials.get(s), earlier_financials.get(s))
            if verdict.status != "pass":
                preset_excluded[s] = "not a turnaround: " + "; ".join(verdict.reasons)
                unranked.append({"symbol": s, "reason": preset_excluded[s], "stage": "preset",
                                 "rule": "not a turnaround"})
    rankable = [s for s in screened_symbols if s not in preset_excluded]

    profile_order = (candidate_mode and pipeline is not None
                     and pipeline.order_by == "profile_score" and pipeline.profile is not None)
    ranked = ranker.rank(
        rankable, indicator_sets, factor_scores, pattern_map, market_regime,
        limit=len(rankable) if profile_order else rank_limit,
    )
    profile_result = None
    momentum_scaling: dict | None = None
    profile_scores: dict[str, object] = {}
    rank_ranges: dict[str, tuple[int, int]] = {}
    profile_positions: dict[str, int] = {}
    if profile_order:
        raw = profiles_mod.raw_features(
            {s: indicator_sets[s] for s in rankable}, fundamentals, financials)
        tag_map = tags or {}
        own_sleeves = pipeline.profile.sleeve_spec
        if own_sleeves is not None and pipeline.preset == dividend_mod.DIVIDEND.id:
            for s in raw:
                raw[s].update(dividend_rows.get(s, {}))
        elif own_sleeves is not None and pipeline.preset == new_listing_mod.STARTUP.id:
            for s in raw:
                raw[s].update(new_listing_mod.startup_features(
                    financials.get(s), prior_financials.get(s), histories[s]["close"]))
        # Where the dividend record was read anyway (a secondary dividend preset), the sector
        # sleeves that prescribe a dividend yield (utilities' value) get the measured one.
        for s, facts in dividend_rows.items():
            if s in raw:
                raw[s]["dividend_yield"] = facts.get("trailing_yield")
        if pipeline.preset == turnaround_mod.TURNAROUND.id:
            for s in raw:
                raw[s].update(turnaround_mod.turnaround_features(
                    financials.get(s), prior_financials.get(s), earlier_financials.get(s),
                    histories[s]["close"]))
        # The technical tilts' sleeves (H17) are measured only when the profile weights them.
        if technical_tilts_mod.SLEEVES & set(pipeline.profile.weights):
            for s in raw:
                raw[s].update(technical_tilts_mod.technical_features(histories[s]))
        # Quality-minus-junk (H23) is cross-sectional: ranked over the names being scored.
        overrides = pipeline.profile.sleeve_overrides or {}
        if any(f.startswith("qmj_") for members in overrides.values() for f in members):
            components = qmj_mod.qmj_features(
                {s: (financials.get(s), prior_financials.get(s), earlier_financials.get(s))
                 for s in raw},
                {s: histories[s]["close"] for s in raw}, bench)
            for s in raw:
                raw[s].update(components.get(s, {}))
        # H26: the momentum sleeve's weight scaled by the momentum factor's own recent volatility
        # (Barroso & Santa-Clara); renormalised (rule 8). The factor is the long-short of the names
        # in THIS run (a filtered query fetches only its own names), which is the spread the
        # momentum sleeve is betting on here; under MIN_NAMES there is no factor and no scaling.
        momentum_mult = None
        if "momentum" in pipeline.profile.weights:
            momentum_mult, momentum_scaling = vsm_mod.momentum_multiplier(
                {s: h["close"] for s, h in histories.items()})
        profile_result = profiles_mod.score_profile(
            pipeline.profile, raw, sectors,
            lambda s: profiles_mod.sleeves_for_profile(
                pipeline.profile, sectors.get(s), tag_map.get(s, ())),
            features=profiles_mod.FEATURES, illiquidity=illiquidity,
            regime={"momentum": momentum_mult} if momentum_mult is not None else None,
        )
        profile_scores = profile_result.scores
        # H27: how much each name's rank depends on which peers are in the set (bootstrap, seeded).
        rank_ranges = profiles_mod.rank_ranges(
            pipeline.profile, raw, sectors,
            lambda s: profiles_mod.sleeves_for_profile(
                pipeline.profile, sectors.get(s), tag_map.get(s, ())),
            features=profiles_mod.FEATURES,
            regime={"momentum": momentum_mult} if momentum_mult is not None else None)
        profile_positions = {s: i for i, s in enumerate(profile_result.order, start=1)}
        by_symbol = {c.symbol: c for c in ranked}
        for symbol in profile_result.unranked:
            unranked.append({"symbol": symbol, "reason": profile_result.scores[symbol].flag,
                             "stage": "profile"})
        ranked = [by_symbol[s] for s in profile_result.order if s in by_symbol][:rank_limit]
        if not ranked:
            log.info("profile %s scored none of %d names", pipeline.profile.id, len(screened_symbols))

    # Size-band gate (H5b). Facts come from measured values only: a name with no liquidity reading
    # has NO percentile (the signals helper would hand it an invented 0.5), and a missing Beneish or
    # Altman stays missing so the small-cap junk gate reads it as "cannot be checked", not "clean".
    size_verdicts: dict[str, object] = {}
    if candidate_mode and pipeline is not None and pipeline.size_band:
        pct = illiq_pct
        for symbol in screened_symbols:
            report = forensics.get(symbol)
            pledge = (fundamentals.get(symbol) or {}).get("promoter_pledge")
            size_verdicts[symbol] = size_profiles_mod.size_gate(pipeline.size_band, {
                "illiquidity_percentile": pct.get(symbol),
                "beneish_m": report.m_score.m if report is not None and report.m_score else None,
                "altman_z": report.z_score.z if report is not None and report.z_score else None,
                "promoter_pledge": pledge,
            })

    # De-correlate before spending LLM calls on two versions of the same bet.
    returns = {
        c.symbol: histories[c.symbol]["close"].pct_change().tail(60).reset_index(drop=True)
        for c in ranked
    }
    # Which of these names lead which. Estimated on the same window and
    # corrected across the whole pair x lag grid: with 15 candidates that is
    # over 600 tests, and keeping whatever looks significant would find
    # structure in a table of random numbers.
    lead_lag = ll_mod.build_network(pd.DataFrame(returns))
    if lead_lag.survived:
        log.info("lead-lag: %d links survived correction", lead_lag.survived)

    if not candidate_mode:
        # Diversification suits a mixed list; on a list the user pinned to one sector it only
        # deletes names the user asked for.
        corr = riskmod.correlation_matrix(returns)
        kept = riskmod.diversify([c.symbol for c in ranked], corr)
        ranked = [c for c in ranked if c.symbol in kept]
    sw.lap("stage2_rank")

    # ---------------------------------------------------------- risk profiles
    risk_profiles = {}
    for c in ranked:
        fvol = riskmod.forecast_volatility(histories[c.symbol]["close"].tail(120))
        risk_profiles[c.symbol] = riskmod.build_profile(
            indicator_sets[c.symbol],
            pattern_map[c.symbol],
            fvol,
            impact_cost=statuses[c.symbol].impact_cost,
            status=statuses[c.symbol],
        )
    sw.lap("risk_profiles")

    # ---------------------------------------------------------- stage 3: analysts
    # Outcome-verified memory enters as m* ids inside the pack, under the same
    # citation rules as facts (FR-804a). Never written from here.
    memory_reader = None
    if store is not None:
        from alphadesk.memory.writer import MemoryReader

        memory_reader = MemoryReader(store)

    # `adapter.news` used to be called once per ranked symbol here and again
    # in the publication-gate loop below - two sequential, blocking calls per
    # symbol for the same data. Fetched once, concurrently, and cached.
    ranked_symbols = [c.symbol for c in ranked]
    news_results = await asyncio.gather(
        *[asyncio.to_thread(adapter.news, s) for s in ranked_symbols]
    )
    news_cache: dict[str, list] = dict(zip(ranked_symbols, news_results))

    packs: dict[str, dict[str, evidence.EvidencePack]] = {}
    dossier_used: dict[str, int] = {}
    dossier_skipped: dict[str, str] = {}

    for c in ranked:
        sym = c.symbol
        research_facts, why_not = _research_facts(
            (dossiers or {}).get(sym), horizon
        ) if dossiers and sym in dossiers else ([], None)
        if research_facts:
            dossier_used[sym] = len(research_facts)
        elif why_not:
            dossier_skipped[sym] = why_not

        trend_map: dict[str, dict] = {}
        try:
            trend_map[sym] = advanced.multi_timeframe_trend(histories[sym])
        except Exception:
            trend_map[sym] = {}

        memories: dict[str, list] = {}
        if memory_reader is not None:
            for agent in ["technical", "fundamental", "news", "macro", "risk"]:
                try:
                    memories[agent] = await memory_reader.for_symbol(
                        sym, agent, market_regime.value
                    )
                except Exception:
                    memories[agent] = []

        packs[sym] = {
            agent: evidence.build(
                agent=agent,
                ind=indicator_sets[sym],
                patterns=pattern_map[sym],
                factors=factor_scores.get(sym),
                risk=risk_profiles[sym],
                status=statuses[sym],
                regime=market_regime,
                regime_detail=regime_detail,
                sector=sectors[sym],
                fundamentals=fundamentals.get(sym),
                news=news_cache.get(sym, []),
                probability=c.probability,
                memories=memories.get(agent, []),
                anomalies=anomaly_map.get(sym),
                trend=trend_map.get(sym),
                character=character_map.get(sym),
                leaders=ll_mod.describe(lead_lag, sym),
                drift=(
                    forensics[sym].drift.to_dict()
                    if sym in forensics and forensics[sym].drift else None
                ),
                dossier_facts=research_facts,
            )
            for agent in ["technical", "fundamental", "news", "macro", "risk"]
        }

    fanout = await fan_out(packs, on_progress=on_progress, use_llm=not candidate_mode)
    sw.lap("stage3_analysts")

    # ---------------------------------------------------------- stage 4: decision
    picks: list[Recommendation] = []
    sector_counts: dict[str, int] = {}
    queue_by_symbol: dict[str, dict] = {}

    # Accuracy-weighted fusion uses measured weights when enough outcomes exist,
    # shrunk toward the prior below the minimum sample size (STAT-2/STAT-3).
    learned_weights = None
    if store is not None:
        try:
            learned_weights = await store.get_agent_accuracy(market_regime.value)
            if not learned_weights:
                # No history in this regime yet - fall back to the pooled slice
                # rather than silently reverting to hand-set priors.
                learned_weights = await store.get_agent_accuracy("all")
        except Exception:
            learned_weights = None

    scored = []
    for c in ranked:
        sym = c.symbol
        decision = fuse(
            fanout.verdicts.get(sym, []), risk_profiles[sym], statuses[sym], market_regime,
            learned_weights=learned_weights,
        )
        scored.append((c, decision))

    scored.sort(key=lambda x: (x[1].action is Action.AVOID, -x[1].conviction))

    # Critic pass on the leading candidates only (FR-312): it may demote, never promote.
    critiques: dict[str, object] = {}
    for c, decision in ([] if candidate_mode else scored[:5]):
        if decision.veto_reason or decision.action is Action.AVOID:
            continue
        crit = await critique(
            c.symbol, fanout.verdicts.get(c.symbol, []), risk_profiles[c.symbol],
            indicator_sets[c.symbol], statuses[c.symbol], decision.dispersion,
        )
        critiques[c.symbol] = crit
        if crit.penalty:
            decision.conviction = max(0.0, round(decision.conviction - crit.penalty, 1))
            if crit.blocks:
                decision.action = Action.WATCH
                decision.veto_reason = f"critic: {crit.concerns[0] if crit.concerns else 'serious concern'}"
            elif decision.conviction < 60 and decision.action is Action.BUY:
                decision.action = Action.ACCUMULATE
            elif decision.conviction < 45:
                decision.action = Action.WATCH

    scored.sort(key=lambda x: (x[1].action is Action.AVOID, -x[1].conviction))

    market_status = "open" if lifecycle.price_is_executable(started)[0] else (
        lifecycle.session_phase(started)
    )
    withheld: list[dict] = []

    for c, decision in scored:
        if not candidate_mode and len(picks) >= settings.final_picks:
            break
        sym = c.symbol
        sector = sectors[sym]
        rp = risk_profiles[sym]

        # R-1 .. R-6: one gate, fixed order, applied to every candidate. Before
        # this the conviction number went straight to the UI, so a pick built on
        # 40% of the history it needed looked identical to one built on all of it.
        readiness = publication.assess_readiness(
            symbol=sym,
            completeness=completeness.get(sym, 1.0),
            bars_available=len(histories[sym]),
            last_bar_ts=histories[sym].index[-1].to_pydatetime()
            if len(histories[sym]) else None,
            analyst_coverage=len(fanout.verdicts.get(sym, [])),
            has_fundamentals=fundamentals.get(sym) is not None,
            has_news=bool(news_cache.get(sym)),
            market_open=market_status == "open",
            now=started,
            daily_bars=True,          # `histories` are daily candles, stamped at midnight
        )
        # An accounting veto outranks conviction: two independent screens
        # agreeing that the books are wrong is not a score to be outweighed by
        # a strong chart.
        size_verdict = size_verdicts.get(sym)
        size_veto = (f"{pipeline.size_band}-cap gate: {size_verdict.reasons[0]}"
                     if size_verdict is not None and size_verdict.status == "avoid" else None)
        veto = accounting_vetoes.get(sym) or decision.veto_reason or size_veto

        gate = publication.decide_publication(
            conviction=decision.conviction,
            readiness=readiness,
            veto_reason=veto,
            risk_reward=rp.risk_reward,
            market_status=market_status,
            portfolio_halted=KILL_SWITCH.engaged,
        )

        if candidate_mode:
            rp_levels = {"entry": rp.entry, "stop_loss": rp.stop_loss, "target1": rp.target1,
                         "suggested_qty": rp.suggested_qty}
            queue_by_symbol[sym] = {
                "symbol": sym, "name": name_of(sym), "sector": sector,
                "probability": c.probability, "action": str(gate.action),
                # Not computed is not zero: an insufficient-data name has no conviction.
                "conviction": None if str(gate.action) == "INSUFFICIENT_DATA" else gate.conviction,
                "reason": gate.reason, "blocked_by": gate.blocked_by, "levels": rp_levels,
                # Rules that would have removed this name in the normal funnel; here they
                # only annotate it.
                "flags": list(screen_notes.get(sym, [])) + (
                    [f"short history: {len(histories[sym])} sessions, so no 200-day average or "
                     "52-week high"] if indicator_sets[sym].ema200 is None else []),
                "profile_score": getattr(profile_scores.get(sym), "score", None),
                "profile_flag": getattr(profile_scores.get(sym), "flag", None),
                "profile_contributions": getattr(profile_scores.get(sym), "contributions", []),
                # H27: position in the profile order and its 90% bootstrap range (None if unknown).
                "profile_rank": profile_positions.get(sym),
                "rank_range": list(rank_ranges[sym]) if sym in rank_ranges else None,
            }
            queue_by_symbol[sym]["flags"] += dividend_flags.get(sym, [])
            other_income = forensics_mod.other_income_flag(financials.get(sym))
            if other_income:
                queue_by_symbol[sym]["flags"].append(other_income)
            if size_verdict is not None:
                queue_by_symbol[sym]["flags"] += list(size_verdict.flags)
                if size_verdict.status == "insufficient":
                    # Cannot be checked is not the same as safe: shown, in its rank position, as a
                    # name we could not form a view on.
                    queue_by_symbol[sym].update({
                        "action": "INSUFFICIENT_DATA", "conviction": None,
                        "reason": f"{pipeline.size_band}-cap gate: {size_verdict.reasons[0]}",
                        "blocked_by": "size_gate"})
            if profile_scores.get(sym) is not None and profile_scores[sym].flag:
                queue_by_symbol[sym]["flags"].append(profile_scores[sym].flag)

        if not gate.actionable:
            # A WATCH that cleared every gate is not blocked, it is simply not
            # yet a recommendation. Labelling it "blocked" would overstate the
            # case against it, which is its own kind of inaccuracy.
            withheld.append({
                "symbol": sym, "action": str(gate.action), "reason": gate.reason,
                "blocked_by": gate.blocked_by or "below_action_threshold",
                "conviction": gate.conviction,
            })
            continue

        if not candidate_mode and sector_counts.get(sector, 0) >= settings.max_per_sector:
            withheld.append({
                "symbol": sym, "action": "WATCH",
                "reason": f"sector cap: already holding {settings.max_per_sector} in {sector}",
                "blocked_by": "sector_cap", "conviction": decision.conviction,
            })
            continue
        if candidate_mode:
            thesis, invalidation = algo_narrative(decision, fanout.verdicts.get(sym, []), rp)
            by = "algo"
        else:
            thesis, invalidation, by = await write_narrative(
                decision, fanout.verdicts.get(sym, []), rp, sym
            )

        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        picks.append(
            Recommendation(
                symbol=sym,
                name=name_of(sym),
                sector=sector,
                rank=len(picks) + 1,
                action=Action(str(gate.action)),
                conviction=gate.conviction,
                dispersion=decision.dispersion,
                ml_probability=c.probability,
                features=c.features,
                entry_low=round(rp.entry * 0.995, 2),
                entry_high=round(rp.entry * 1.005, 2),
                stop_loss=rp.stop_loss,
                target1=rp.target1,
                target2=rp.target2,
                risk_reward=rp.risk_reward,
                suggested_qty=rp.suggested_qty,
                horizon=horizon,
                thesis=thesis,
                invalidation=invalidation,
                patterns=pattern_map[sym],
                agent_breakdown=decision.breakdown,
                veto_reason=veto,
                critic_concerns=getattr(critiques.get(sym), "concerns", []),
                critic_penalty=getattr(critiques.get(sym), "penalty", 0.0),
                cost_adjusted_target_pct=round((rp.target1 / rp.entry - 1) * 100, 2),
                generated_by=by,
                blocked_by=gate.blocked_by,
                action_definition=gate.definition or {},
                market_note=gate.market_note,
                data_completeness=round(completeness.get(sym, 1.0), 4),
            )
        )
    sw.lap("stage4_decision")

    ranked_queue: list[dict] = []
    if candidate_mode:
        algo_rank = 0
        for c in ranked:                                         # the ranker's order, not conviction's
            entry = queue_by_symbol.get(c.symbol)
            if entry is None:
                continue
            # Beginner: a name a safety gate blocked is LEFT OUT and reported, not listed as AVOID.
            # The rest keep the ranker's order; the left-out names take no rank.
            veto = presets_mod.safety_gate(entry.get("blocked_by")) if beginner_active else None
            if veto is not None:
                unranked.append({"symbol": c.symbol, "reason": entry["reason"], "stage": "safety",
                                 "rule": veto[1], "safety": True, "kind": veto[0],
                                 "checks": [entry["blocked_by"]]})
                continue
            algo_rank += 1
            entry["algo_rank"] = algo_rank
            ranked_queue.append(entry)

    # ------------------------------------------------- stage 5: the book
    #
    # Everything above sized each name alone. This is the first point that asks
    # what they add up to: ten positions each risking 1% is not a 10% budget if
    # six of them are the same bet.
    allocation = None
    if len(picks) >= 2:
        book_returns = pd.DataFrame({
            p.symbol: histories[p.symbol]["close"].pct_change().tail(180)
            .reset_index(drop=True)
            for p in picks
            if p.symbol in histories
        }).dropna(how="all")

        if not book_returns.empty:
            allocation = pf.allocate(book_returns, target_vol=settings.target_volatility)

            # The suggested quantity becomes the book's share of capital rather
            # than a standalone risk budget. Without this the weights are a
            # number on a page and the sizing is unchanged.
            for pick in picks:
                weight = allocation.weights.get(pick.symbol)
                if weight is None or pick.entry_high <= 0:
                    continue
                pick.portfolio_weight = round(float(weight), 4)
                pick.suggested_qty = max(
                    0, int(settings.default_capital * weight / pick.entry_high)
                )

            log.info(
                "book: %s, %.1f effective positions, %s",
                allocation.method,
                allocation.diagnostics.get("effective_positions", 0.0),
                allocation.scaled.reason if allocation.scaled else "unscaled",
            )
    sw.lap("stage5_book")

    degraded = not fanout.quorum_met
    return CycleResult(
        run_id=run_id,
        started_at=started,
        finished_at=datetime.now(timezone.utc),
        regime=market_regime,
        universe_size=len(symbols),
        screened=len(screened),
        ranked=len(ranked),
        picks=picks,
        allocation=allocation.to_dict() if allocation else {},
        withheld=withheld,
        decision_audit=replay.build_audit(packs, fanout.verdicts),
        ranked_queue=ranked_queue, unranked=unranked,
        profile_trace=({} if profile_result is None else {
            "profile": pipeline.profile.id, "method": profile_result.method,
            "sector_neutral": profile_result.sector_neutral,
            "dropped_features": profile_result.dropped_features,
            "thin_sleeves": profile_result.thin_sleeves,
            "caveats": profile_result.caveats,
            "momentum_scaling": momentum_scaling,
            "sleeve_weights": profile_result.sleeve_weights,
            "scored": len(profile_result.order), "not_ranked": len(profile_result.unranked),
            "rank_range": {"draws": profiles_mod.BOOTSTRAP_DRAWS, "seed": profiles_mod.BOOTSTRAP_SEED,
                           "percentiles": [5, 95]},
            "text": profile_result.trace_lines()}),
        kill_switch=KILL_SWITCH.to_dict(),
        degraded=degraded,
        degraded_reason=(
            f"quorum not met — analysts unavailable: "
            f"{', '.join(sorted(fanout.timed_out | fanout.failed))}"
            if degraded
            else None
        ),
        stage_timings_ms=sw.timings,
        agent_stats={
            "completed": sorted(fanout.completed),
            "timed_out": sorted(fanout.timed_out),
            "failed": sorted(fanout.failed),
            "validator_rejection_rate": round(fanout.rejection_rate, 4),
            "fanout_ms": round(fanout.elapsed_ms, 1),
            "llm_enabled": settings.llm_enabled,
            "calendar": calendar,
            "candidate_mode": (
                {"limit": candidate_limit, "not_analysed": len(screened) - len(ranked),
                 "unranked": len(unranked), "analysts": "algorithmic"}
                if candidate_mode else None
            ),
            "data_unavailable": _unavailable_summary(data_unavailable, len(tradable_symbols)),
            "dossiers": {"used": dossier_used, "skipped": dossier_skipped},
            "rejected_by_screen": len(rejections),
            "regime_detail": regime_detail,
            "critiqued": len(critiques),
            "learned_weights_used": bool(learned_weights),
            "memories_injected": sum(
                len(p.memories) for by_agent in packs.values() for p in by_agent.values()
            ),
        },
    )

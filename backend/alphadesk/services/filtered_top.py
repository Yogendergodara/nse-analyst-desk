"""The filtered Top 10: read the query, rank, research with backfill (P-9).

    1. an LLM reads the query into filters over the REAL universe (never tickers)
    2. the algorithm filters and ranks - a queue in rank order
    3. an LLM researches candidates and approves, flags or rejects, with citations;
       a rejected candidate is replaced by the next in the queue, until enough have
       passed or the queue, the candidate cap or the time budget runs out
    4. the list is the passed names in ALGORITHM order; research decides in or out,
       never the order

Every LLM step is a seam in `Deps`, so all of this loop's rules - queue, backfill,
labels, cache, storage, budget, always-a-result - are tested with fakes. What the seams
do with a real model is a separate claim and is recorded as not verified.

Nothing here writes a published run, tracks a position or touches the accuracy record:
a user's filter is a query result, not the desk's view (NEXT_FIXES P-3).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from alphadesk.agents.research_verdict import Verdict, overrule_verified

BUYABLE = ("BUY", "ACCUMULATE")


@dataclass
class Candidate:
    """One eligible name, ranked by the algorithm. Every field is arithmetic or a gate
    result; none of it comes from a model."""

    symbol: str
    name: str
    sector: str
    algo_rank: int
    probability: float
    action: str
    conviction: float | None = None
    reason: str = ""
    blocked_by: str | None = None
    levels: dict = field(default_factory=dict)
    # Rules the normal funnel would have removed this name for (thin liquidity, price
    # floor...). Here they annotate the row; they do not remove it.
    flags: list[str] = field(default_factory=list)
    # The profile score this name was ordered by (None under the default ranker order), and how
    # many of the profile's sleeves it could be scored on when that was fewer than all.
    profile_score: float | None = None
    profile_flag: str | None = None
    # The profile score taken apart per sleeve and measure (profiles.SymbolScore.contributions).
    profile_contributions: list[dict] = field(default_factory=list)
    # Position in the profile order (of every scored name) and its 90% bootstrap range (H27).
    profile_rank: int | None = None
    rank_range: list[int] | None = None
    # Facts the code holds for this name (sector, size band, listing date, founding year, ownership):
    # research is told they are verified, and a reject disputing one removes nothing (H15).
    verified: dict = field(default_factory=dict)


@dataclass
class Eligible:
    symbols: list[str]
    reason: str = ""
    emptied_by: str | None = None
    dropped: dict[str, int] = field(default_factory=dict)
    # Matched every other filter, but a numeric one could not be checked (value unknown).
    unchecked: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)       # each filter's in / out, in order
    # True when the list is empty because the data a filter needs is missing, not because nothing
    # matched: "cannot say", which the response and the UI must not show as "0 results".
    unavailable: bool = False


@dataclass
class Closest:
    """The nearest real matches when the exact query matches nothing."""

    emptied_by: str
    options: list[dict]


@dataclass
class RankOutcome:
    candidates: list[Candidate]
    unrankable: list[dict] = field(default_factory=list)
    note: str = ""       # why nothing could be ranked (data outage, calendar...), if so
    trace: dict = field(default_factory=dict)     # how the profile scored them (dropped features...)


@dataclass
class FilteredTopConfig:
    target: int = 10
    spare: int = 2
    max_candidates: int = 30
    time_budget_s: float = 90.0
    concurrency: int = 6
    min_rankable: int = 15


class VerdictCache:
    """Verdicts keyed by (symbol, the reading of the query): the same stock answers a
    different question differently. Unavailable verdicts are never cached, and an
    expired one is a miss."""

    def __init__(self, ttl_seconds: float = 24 * 3600, clock: Callable[[], float] = time.monotonic):
        self.ttl, self._clock = ttl_seconds, clock
        self._items: dict[tuple[str, str], tuple[float, Verdict]] = {}

    def get(self, symbol: str, signature: str) -> Verdict | None:
        hit = self._items.get((symbol, signature))
        if hit is None:
            return None
        stored_at, verdict = hit
        if self._clock() - stored_at >= self.ttl:
            del self._items[(symbol, signature)]
            return None
        return verdict

    def put(self, symbol: str, signature: str, verdict: Verdict, age_seconds: float = 0.0) -> None:
        if verdict.verdict != "unavailable":
            self._items[(symbol, signature)] = (self._clock() - age_seconds, verdict)

    def rehydrate(self, rows: list[dict], now: datetime | None = None) -> int:
        """Refill from stored verdicts after a restart; returns how many entries were loaded.

        Only what the running process would still have served: verdicts younger than the ttl (each
        keeps its REMAINING life, not a fresh one), real ones (never 'unavailable'), and original
        judgements (a cached replay is not a new one). Where a question was researched twice the
        newest wins. A row that cannot be read is skipped.
        """
        now = now or datetime.now(timezone.utc)
        newest: dict[tuple[str, str], tuple[float, Verdict]] = {}
        for row in rows:
            if row.get("cached") or row.get("verdict") == "unavailable":
                continue
            try:
                verdict = Verdict.from_dict(row["payload"], symbol=row["symbol"])
                decided = row["decided_at"]
                if not isinstance(decided, datetime):
                    decided = datetime.fromisoformat(str(decided).replace("Z", "+00:00"))
                if decided.tzinfo is None:
                    decided = decided.replace(tzinfo=timezone.utc)
                key = (row["symbol"], row["reading"])
            except Exception:
                continue
            if verdict.verdict == "unavailable":
                continue
            age = max((now - decided).total_seconds(), 0.0)
            if age >= self.ttl:
                continue
            if key not in newest or age < newest[key][0]:
                newest[key] = (age, verdict)
        for (symbol, signature), (age, verdict) in newest.items():
            self.put(symbol, signature, verdict, age_seconds=age)
        return len(newest)


@dataclass
class Deps:
    read: Callable[[str], Awaitable[Any]]
    resolve: Callable[[Any], Awaitable[Eligible]]
    closest: Callable[[Any], Awaitable[Closest | None]]
    rank: Callable[[list[str]], Awaitable[RankOutcome]]
    research: Callable[[Candidate, Any], Awaitable[Verdict]]
    cache: VerdictCache
    save_verdicts: Callable[[list[dict]], Awaitable[None]] | None = None
    # Extra top-level facts about how the reading was resolved (e.g. which size-band list was
    # used and its date). Called with the reading; shown in the response as given.
    extras: Callable[[Any], dict] | None = None
    # The router (H6/H7): reading -> Pipeline, and a ranker that takes it. Both optional so the loop
    # is testable without them; when set, the pipeline decides the profile, the gates and the order.
    route: Callable[[Any], Any] | None = None
    rank_pipeline: Callable[[list[str], Any], Awaitable[RankOutcome]] | None = None


class FilteredTop:
    def __init__(self, query: str, reading: Any, config: FilteredTopConfig, deps: Deps,
                 clock: Callable[[], float]) -> None:
        self.query, self.reading, self.config, self.deps, self.clock = (
            query, reading, config, deps, clock)
        self.request_id = str(uuid.uuid4())
        # Whose request this is. A result is a user's own query and the names they were shown;
        # set by the caller, and every read of it must check it.
        self.owner: str | None = None
        self.extras: dict = {}
        self.status = "ok"
        self.eligible = 0
        self.queue: list[Candidate] = []
        self.unrankable: list[dict] = []
        self.unchecked: list[dict] = []
        self.filter_steps: list[dict] = []
        self.analysed = 0
        self.passed: list[tuple[Candidate, Verdict]] = []
        self.rejected: list[tuple[Candidate, Verdict]] = []
        self.researched = 0
        self.cache_hits = 0
        self.no_match_reason = ""
        self.rank_note = ""
        self.emptied_by: str | None = None
        self.unavailable = False
        self.closest: Closest | None = None
        self.pipeline: Any = None
        self.rank_trace: dict = {}
        self._started = clock()

    # ------------------------------------------------------------------ the loop

    async def advance(self, use_budget: bool = True) -> None:
        cfg = self.config
        first = True
        while (len(self.passed) < cfg.target and self.queue
               and self.researched < cfg.max_candidates):
            # The first batch always runs: an answer with no research at all would be
            # the empty page this exists to prevent.
            if not first and use_budget and self.clock() - self._started > cfg.time_budget_s:
                self.status = "partial"
                return
            slots = cfg.target - len(self.passed)
            take = min(slots + cfg.spare, len(self.queue), cfg.max_candidates - self.researched)
            batch = [self.queue.pop(0) for _ in range(take)]
            verdicts = await self._research(batch)
            for candidate, verdict in zip(batch, verdicts):        # queue (algorithm) order
                (self.rejected if verdict.verdict == "reject" else self.passed).append(
                    (candidate, verdict))
            self.researched += len(batch)
            first = False
        self.status = "ok"

    async def resume(self) -> "FilteredTop":
        """Finish a partial run: same request, no time budget."""
        await self.advance(use_budget=False)
        return self

    async def _research(self, batch: list[Candidate]) -> list[Verdict]:
        gate = asyncio.Semaphore(self.config.concurrency)
        signature = self.reading.signature

        async def one(candidate: Candidate) -> tuple[Verdict, bool]:
            cached = self.deps.cache.get(candidate.symbol, signature)
            if cached is not None:
                return cached, True
            async with gate:
                verdict = await self.deps.research(candidate, self.reading)
            # Defence in depth: whatever produced this, a reject carries a cited concern
            # or it is not a reject.
            if verdict.verdict == "reject" and not any(c.cites for c in verdict.concerns):
                verdict.verdict, verdict.downgraded_from = "flag", "reject"
                verdict.downgrade_reason = verdict.downgrade_reason or "no valid citation"
            overrule_verified(verdict, candidate.verified)
            self.deps.cache.put(candidate.symbol, signature, verdict)
            return verdict, False

        gathered = await asyncio.gather(*[one(c) for c in batch])
        self.cache_hits += sum(1 for _, hit in gathered if hit)
        # A cached verdict is a copy (its object is shared), and the verified-facts rule is applied to
        # it again: it may predate the rule, or this name's facts may have been re-read since.
        results = [(overrule_verified(_copy_cached(v), c.verified) if hit else v, hit)
                   for c, (v, hit) in zip(batch, gathered)]

        if self.deps.save_verdicts is not None:
            now = datetime.now(timezone.utc).isoformat()
            profile_id = self._ordering_profile_id()
            await self.deps.save_verdicts([
                {
                    "request_id": self.request_id, "symbol": c.symbol, "algo_rank": c.algo_rank,
                    "probability": c.probability, "action": c.action, "verdict": v.verdict,
                    "summary": v.summary, "concerns": [x.to_dict() for x in v.concerns],
                    "uncited": list(v.uncited), "model": v.model, "prompt_version": v.prompt_version,
                    "reading": signature, "reading_text": self.reading.read_as,
                    "decided_at": now, "cached": hit,
                    # The whole verdict, sources included, so a restart can serve it again with
                    # its citations still resolving.
                    "payload": v.to_dict(),
                    # What ordered the list, so a matured outcome can be joined to the score it
                    # was ranked by (Stage 6 IC, H19). The score is unrounded; both are None
                    # under the default ranker order, where no profile score ordered anything.
                    "profile_id": profile_id,
                    "profile_score": c.profile_score if profile_id is not None else None,
                }
                for c, (v, hit) in zip(batch, results)
            ])

        return [verdict for verdict, _ in results]

    def _ordering_profile_id(self) -> str | None:
        """The profile whose score ordered the queue, or None when the ranker's order stands."""
        p = self.pipeline
        profile = getattr(p, "profile", None)
        if profile is None or getattr(p, "order_by", None) != "profile_score":
            return None
        return profile.id

    # ------------------------------------------------------------------ the answer

    @property
    def rows(self) -> list[tuple[Candidate, Verdict]]:
        return sorted(self.passed, key=lambda cv: cv[0].algo_rank)[: self.config.target]

    def _research_available(self) -> bool | None:
        verdicts = [v for _, v in self.passed + self.rejected]
        if not verdicts:
            return None
        return any(v.verdict != "unavailable" for v in verdicts)

    def _label(self) -> str:
        cfg, read_as, n = self.config, self.reading.read_as, len(self.rows)
        if self.status == "refused":
            return f"Not supported: {self.no_match_reason}"
        if self.status == "no_exact_match" and self.unavailable:
            return f"Cannot answer {read_as}: {self.emptied_by} data not available"
        if self.status == "no_exact_match":
            return f"No exact match for {read_as}"

        if self.rank_note and not self.passed and not self.rejected:
            return f"{self.eligible} matched {read_as}; none could be ranked"

        if self.eligible < cfg.min_rankable:
            if n == self.eligible:
                label = f"All {self.eligible} ranked within {read_as}"
            else:
                label = (f"{n} of {self.eligible} passed research · "
                         f"ranked within {self.eligible} {read_as}")
        elif n == cfg.target:
            label = f"Top {cfg.target} · {read_as}"
        else:
            label = f"{n} passed of {self.researched} researched · {read_as}"

        if self._research_available() is False:
            label += " · research unavailable"
        if self.status == "partial":
            label += f" · {self._pending()} still being researched"
        return label

    def _pending(self) -> int:
        return max(self.config.target - len(self.passed), 0) if self.status == "partial" else 0

    def _message(self) -> str:
        read_as = self.reading.read_as
        if self.status == "refused":
            return f"{self.no_match_reason}. Nothing was ranked and no fallback list is shown."
        if self.status == "no_exact_match" and self.unavailable:
            base = (f"{self.no_match_reason[:1].upper()}{self.no_match_reason[1:]}. "
                    "Nothing is listed as a match because this could not be checked; it is not "
                    "an empty result.")
            if self.closest and self.closest.options:
                base += " The nearest real matches are listed separately below; they do not satisfy the query."
            return base
        if self.status == "no_exact_match":
            base = (f"No stock in the covered universe matches {read_as}. "
                    f"{self.no_match_reason}".strip())
            if self.emptied_by:
                base += f" The filter that emptied the list: {self.emptied_by}."
            if self.closest and self.closest.options:
                base += " The nearest real matches are listed separately below; they do not satisfy the query."
            return base
        if self.rank_note and not self.passed and not self.rejected:
            return (f"{self.eligible} companies match {read_as}, but none could be ranked: "
                    f"{self.rank_note}")
        parts = [f"{len(self.rows)} names matching {read_as}, in the algorithm's order."]
        if self.rejected:
            parts.append(f"{len(self.rejected)} rejected on cited evidence and replaced.")
        if self._research_available() is False:
            parts.append("Research was unavailable, so nothing was reviewed.")
        if self._safety:
            parts.append(f"{len(self._safety)} left out for safety - a deterministic check failed "
                         "or could not be run (listed separately, never as matches).")
        if self._unrankable_only:
            parts.append(f"{len(self._unrankable_only)} matching names could not be ranked (listed separately).")
        if self.unchecked:
            parts.append(f"{len(self.unchecked)} names could not be checked against a filter "
                         "because the value is unknown (listed separately, not as matches).")
        return " ".join(parts)

    def _steps(self) -> list[dict]:
        """From the universe to the list analysed: every filter, then the cycle's own stages, each
        starting where the previous one ended. Empty for a refusal - nothing was filtered."""
        if self.status == "refused":
            return []
        steps = [dict(s) for s in self.filter_steps]
        if self.status == "no_exact_match" or self.eligible == 0:
            return steps
        current = self.eligible

        def add(name: str, count: int, **extra) -> None:
            nonlocal current
            steps.append({"step": name, "in": current, "out": current - count, **extra})
            current -= count

        by_stage: dict[str, int] = {}
        for u in self.unrankable:
            by_stage[u.get("stage", "data")] = by_stage.get(u.get("stage", "data"), 0) + 1
        add("data_rules", by_stage.get("data", 0),
            note="history, tradability and surveillance")
        preset = getattr(self.pipeline, "preset", None)
        if by_stage.get("preset") or (preset and preset == "preset.beginner"):
            # Which rule removed how many (a primary and a secondary preset can both remove names).
            removed: dict[str, int] = {}
            for u in self.unrankable:
                if u.get("stage") == "preset" and u.get("rule"):
                    removed[u["rule"]] = removed.get(u["rule"], 0) + 1
            add(f"eligibility.{preset}", by_stage.get("preset", 0),
                **({"removed": removed} if removed else {}))
        if self.rank_trace.get("profile"):
            add("score.profile", by_stage.get("profile", 0), profile=self.rank_trace["profile"],
                note="not ranked: under 60% of the profile's weight measurable")
        # What the research loop was given: the candidate limit cuts the tail, never the order.
        gated = by_stage.get("safety", 0)
        add("candidate_limit", current - self.analysed - gated, limit=self.config.max_candidates)
        if gated:
            add("safety.left_out", gated, note="beginner: a safety gate failed or could not run")
        return steps

    @property
    def _safety(self) -> list[dict]:
        return [u for u in self.unrankable if u.get("safety")]

    @property
    def _unrankable_only(self) -> list[dict]:
        return [u for u in self.unrankable if not u.get("safety")]

    def _safety_section(self) -> dict | None:
        """The beginner's 'left out for safety' section: every name, the rule, and whether the
        check failed or could not be run - counted apart, since 'could not check' is not 'failed'."""
        left = self._safety
        if not left:
            return None
        by_rule: dict[str, int] = {}
        for u in left:
            for check in u.get("checks") or [u.get("rule") or "unknown"]:
                by_rule[check] = by_rule.get(check, 0) + 1
        return {
            "failed": sum(1 for u in left if u.get("kind") == "failed"),
            "could_not_check": sum(1 for u in left if u.get("kind") == "could_not_check"),
            "by_rule": dict(sorted(by_rule.items())),
            "names": [{"symbol": u["symbol"], "kind": u.get("kind"), "checks": u.get("checks", []),
                       "reason": u["reason"]} for u in left],
        }

    def _contract(self) -> dict:
        """The §10 response contract, derived from the pipeline and the run - no new decisions."""
        p = self.pipeline
        profile = None if p is None or p.profile is None else {
            "id": p.profile.id, "weights": dict(sorted(p.profile.weights.items())),
            "source": p.profile.source}
        return {
            # Alternative readings come only from the model; the keyword reader proposes none.
            "alternatives": list(getattr(self.reading, "alternatives", []) or []),
            "concepts_applied": [] if p is None else list(p.applied),
            "concepts_ignored": [] if p is None else [dict(i) for i in p.ignored],
            "concepts_unavailable": [] if p is None else [dict(u) for u in p.unavailable],
            "profile": profile,
        }

    def to_dict(self) -> dict:
        rows = self.rows
        return {
            **self.extras,
            "query": self.query,
            "request_id": self.request_id,
            "status": self.status,
            "label": self._label(),
            "message": self._message(),
            "read_as": self.reading.to_dict(),
            "rows": [
                {
                    "rank": i, "algo_rank": c.algo_rank, "symbol": c.symbol, "name": c.name,
                    "sector": c.sector, "action": c.action, "conviction": c.conviction,
                    "reason": c.reason, "probability": c.probability, "levels": c.levels,
                    "flags": list(c.flags),
                    "profile_score": None if c.profile_score is None else round(c.profile_score, 1),
                    "profile_flag": c.profile_flag,
                    # Unrounded so the reader can add them up to the score; the UI rounds.
                    "contributions": c.profile_contributions,
                    "profile_rank": c.profile_rank, "rank_range": c.rank_range,
                    # Who says this is a PSU / MNC: DIPAM with its date, the disclosure with its
                    # quote, or both (H14). None = no source stated one.
                    "ownership": ({"class": c.verified["ownership"],
                                   "source": c.verified.get("ownership_source"),
                                   "claims": c.verified.get("ownership_claims", [])}
                                  if c.verified.get("ownership") else None),
                    "research": v.to_dict(),
                }
                for i, (c, v) in enumerate(rows, start=1)
            ],
            "rejected": [
                {"symbol": c.symbol, "algo_rank": c.algo_rank, "name": c.name,
                 "reason": v.summary, "concerns": [x.to_dict() for x in v.concerns]}
                for c, v in sorted(self.rejected, key=lambda cv: cv[0].algo_rank)
            ],
            "unrankable": self._unrankable_only,
            # Beginner only: names a safety check removed or could not check. Never in `rows`.
            "left_out_for_safety": self._safety_section(),
            "unchecked": self.unchecked,
            # Set only when a filter's data is missing: the UI shows `reason` as given, never "0".
            "unavailable": ({"filter": self.emptied_by, "reason": self.no_match_reason}
                            if self.unavailable else None),
            "closest": {
                "emptied_by": self.closest.emptied_by if self.closest else self.emptied_by,
                "options": self.closest.options if self.closest else [],
            },
            **self._contract(),
            "pipeline": None if self.pipeline is None else {
                **self.pipeline.to_dict(), "pipeline_hash": self.pipeline.pipeline_hash},
            "ranked_for": None if self.pipeline is None else self.pipeline.ranked_for,
            "trace": {
                "plan_hash": None if self.pipeline is None else self.pipeline.plan_hash,
                "pipeline_hash": None if self.pipeline is None else self.pipeline.pipeline_hash,
                "read_as": self.reading.read_as,
                "profile": None if self.pipeline is None or self.pipeline.profile is None
                else self.pipeline.profile.id,
                "tilts": [] if self.pipeline is None else list(self.pipeline.tilts),
                "horizon": None if self.pipeline is None else self.pipeline.horizon,
                "gates": [] if self.pipeline is None else list(self.pipeline.gates),
                "steps": self._steps(),
                **{k: v for k, v in self.rank_trace.items() if k != "profile"},
            },
            "meta": {
                "eligible": self.eligible, "researched": self.researched,
                "passed": len(self.passed), "rejected": len(self.rejected),
                "buyable_now": sum(1 for c, _ in rows if c.action in BUYABLE),
                "pending": self._pending(), "cache_hits": self.cache_hits,
                "research_available": self._research_available(),
                "target": self.config.target,
            },
        }


def _copy_cached(verdict: Verdict) -> Verdict:
    import copy

    duplicate = copy.copy(verdict)
    duplicate.cached = True
    return duplicate


async def run_filtered_top(
    query: str, deps: Deps, config: FilteredTopConfig | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FilteredTop:
    """Read, resolve, rank, research with backfill. Always returns an answer."""
    config = config or FilteredTopConfig()
    reading = await deps.read(query)
    run = FilteredTop(query, reading, config, deps, clock)
    if deps.extras is not None:
        run.extras = deps.extras(reading)
    pipeline = deps.route(reading) if deps.route is not None else None
    run.pipeline = pipeline
    if pipeline is not None and pipeline.refusal:
        # Understood and declined: no filter run, no ranking, no closest matches (a fallback list
        # here would answer a question the system has said it does not answer).
        run.status = "refused"
        run.no_match_reason = pipeline.refusal
        return run

    eligible = await deps.resolve(reading)
    run.unchecked = list(eligible.unchecked)
    run.filter_steps = list(eligible.steps)
    if not eligible.symbols:
        run.status = "no_exact_match"
        run.no_match_reason = eligible.reason
        run.emptied_by = eligible.emptied_by
        run.unavailable = eligible.unavailable
        run.closest = await deps.closest(reading)
        return run

    run.eligible = len(eligible.symbols)
    if pipeline is not None and deps.rank_pipeline is not None:
        ranked = await deps.rank_pipeline(eligible.symbols, pipeline)
    else:
        ranked = await deps.rank(eligible.symbols)
    run.unrankable = ranked.unrankable
    run.rank_note = ranked.note
    run.rank_trace = ranked.trace
    run.queue = sorted(ranked.candidates, key=lambda c: c.algo_rank)
    run.analysed = len(ranked.candidates)
    await run.advance()
    return run

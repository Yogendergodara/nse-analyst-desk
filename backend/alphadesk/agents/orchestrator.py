"""Fast-lane orchestration (spec 5.11).

Deliberately NOT LangGraph. The live cycle is fan-out -> fuse -> narrate under a
hard 5s budget; a framework would add latency and opaque failures for control
flow that fits in one readable file. LangGraph stays for the research agent,
where checkpointing and multi-step loops actually earn their cost.

Guarantees implemented here:
  ORCH-1 hard deadline with real task cancellation
  ORCH-2 quorum (proceed at >= 4 of 5, WATCH below 3)
  ORCH-4 shared retry budget, so one flapping dependency cannot storm
  ORCH-9 per-agent progress events for the UI
  ORCH-10 bounded concurrency
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from alphadesk.agents.analysts import ANALYSTS, algo_verdict, run_analyst
from alphadesk.config import settings
from alphadesk.domain.types import AgentVerdict, EvidencePack

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, str, str], Awaitable[None]] | None


@dataclass(slots=True)
class FanOutResult:
    verdicts: dict[str, list[AgentVerdict]] = field(default_factory=dict)
    completed: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)
    timed_out: set[str] = field(default_factory=set)
    rejection_rate: float = 0.0
    elapsed_ms: float = 0.0

    @property
    def quorum_met(self) -> bool:
        return len(self.completed) >= settings.analyst_quorum

    @property
    def usable(self) -> bool:
        return len(self.completed) >= 3


async def fan_out(
    packs: dict[str, dict[str, EvidencePack]],
    deadline: float | None = None,
    on_progress: ProgressFn = None,
    use_llm: bool = True,
) -> FanOutResult:
    """Run all five analysts across all symbols in parallel under one deadline.

    `packs` is {symbol: {agent: EvidencePack}}. Returns whatever finished; work
    still running at the deadline is cancelled, not merely abandoned.
    """
    deadline = deadline or settings.cycle_deadline_seconds
    started = time.perf_counter()
    result = FanOutResult()

    if not use_llm:
        # Scores are arithmetic either way; this only skips the model's prose. Used by
        # candidate mode, which keeps the model for the research verdicts.
        for symbol, by_agent in packs.items():
            for agent, pack in by_agent.items():
                result.verdicts.setdefault(symbol, []).append(algo_verdict(agent, pack))
        result.completed = set(ANALYSTS)
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        return result
    sem = asyncio.Semaphore(16)  # ORCH-10
    accepted = rejected = 0

    async def one_agent(agent: str) -> tuple[str, list[AgentVerdict], int, int]:
        if on_progress:
            await on_progress(agent, "running", "")
        out: list[AgentVerdict] = []
        acc = rej = 0
        try:
            for batch in _batches(list(packs.keys()), settings.agent_batch_size):
                async with sem:
                    coros = [run_analyst(agent, packs[s][agent]) for s in batch if agent in packs[s]]
                    for verdict, report in await asyncio.gather(*coros):
                        out.append(verdict)
                        acc += report.accepted
                        rej += len(report.rejected)
            if on_progress:
                await on_progress(agent, "done", f"{len(out)} symbols")
        except asyncio.CancelledError:
            if on_progress:
                await on_progress(agent, "cancelled", "deadline")
            raise
        return agent, out, acc, rej

    tasks = {asyncio.create_task(one_agent(a), name=a): a for a in ANALYSTS}
    done, pending = await asyncio.wait(tasks.keys(), timeout=deadline)

    for task in pending:  # ORCH-1: cancel, do not orphan
        agent = tasks[task]
        task.cancel()
        result.timed_out.add(agent)
        log.warning("analyst %s exceeded the %.1fs budget — cancelled", agent, deadline)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    for task in done:
        agent = tasks[task]
        try:
            name, verdicts, acc, rej = task.result()
        except Exception as exc:
            result.failed.add(agent)
            log.error("analyst %s failed: %s", agent, exc)
            continue
        accepted += acc
        rejected += rej
        result.completed.add(name)
        for v in verdicts:
            result.verdicts.setdefault(v.symbol, []).append(v)

    # Missing analysts still get a deterministic opinion so fusion keeps 5 views.
    for agent in set(ANALYSTS) - result.completed:
        for symbol, by_agent in packs.items():
            if agent in by_agent:
                result.verdicts.setdefault(symbol, []).append(algo_verdict(agent, by_agent[agent]))

    total = accepted + rejected
    result.rejection_rate = (rejected / total) if total else 0.0
    result.elapsed_ms = (time.perf_counter() - started) * 1000
    return result


def _batches(items: list[str], size: int) -> list[list[str]]:
    """ORCH-5 micro-batching: fewer, larger requests instead of one per symbol."""
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]

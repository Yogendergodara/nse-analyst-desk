"""Agent contracts, replay and resilience (GAPS AG-2 … AG-13).

The agent layer worked but could not be held to account. There was no way to
version a prompt, no way to reproduce a past decision, no per-tool timeout, and
a failing dependency could be retried indefinitely by every agent at once.

Implemented here:

  AG-2   schema versioning for agent output, with migration between versions
  AG-3   prompt registry: versioned, hashed, rollback-able
  AG-4   per-tool-call timeout, not just a whole-agent deadline
  AG-5   circuit breaker per agent and per tool
  AG-6   deterministic replay of a past decision from its stored inputs
  AG-7   conflicting evidence-id resolution
  AG-9   evidence pack schema version, fact caps, priority and content hash
  AG-10  memory items carry src and as_of exactly as facts do
  AG-11  dossier claims mapped into the fact-id space so they can be cited
  AG-12  memory provenance and poisoning detection
  AG-13  explicit consent before any user-memory inference
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)


# ===========================================================================
# AG-2: agent output schema versioning
# ===========================================================================

CURRENT_SCHEMA_VERSION = "2.0"

SCHEMA_HISTORY = {
    "1.0": "score, confidence, stance, key_points as plain strings",
    "2.0": "key_points became {claim, cites[]} so every claim is traceable",
}


class SchemaError(ValueError):
    pass


def migrate_agent_output(payload: dict, from_version: str,
                         to_version: str = CURRENT_SCHEMA_VERSION) -> dict:
    """Bring a stored agent verdict up to the current shape.

    Without this, a stored decision from an older release cannot be replayed,
    and the accuracy record silently loses everything written before the last
    schema change.
    """
    if from_version == to_version:
        return payload
    if from_version not in SCHEMA_HISTORY:
        raise SchemaError(f"unknown schema version {from_version!r}")

    migrated = dict(payload)

    if from_version == "1.0" and to_version == "2.0":
        # v1 stored bare strings; they have no citations and must not acquire
        # fabricated ones, so they migrate as explicitly uncited.
        migrated["key_points"] = [
            {"claim": str(point), "cites": [], "legacy_uncited": True}
            for point in payload.get("key_points", [])
        ]
        migrated["schema_version"] = "2.0"
        return migrated

    raise SchemaError(f"no migration path from {from_version} to {to_version}")


def validate_schema_version(payload: dict) -> str:
    version = payload.get("schema_version", "1.0")
    if version not in SCHEMA_HISTORY:
        raise SchemaError(
            f"agent output declares schema {version!r}, which this build does not know"
        )
    return version


# ===========================================================================
# AG-3: prompt registry
# ===========================================================================


@dataclass(frozen=True)
class PromptVersion:
    agent: str
    version: str
    body: str
    created_at: datetime
    note: str = ""

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.body.encode()).hexdigest()[:16]


class PromptRegistry:
    """Versioned prompts with rollback.

    A prompt is as much a part of the model as its weights: changing one changes
    every downstream number. A decision that cannot name the prompt that produced
    it is not reproducible.
    """

    def __init__(self) -> None:
        self._versions: dict[str, list[PromptVersion]] = {}
        self._active: dict[str, str] = {}

    def register(self, agent: str, body: str, version: str | None = None,
                 note: str = "", activate: bool = True) -> PromptVersion:
        history = self._versions.setdefault(agent, [])
        version = version or f"v{len(history) + 1}"

        entry = PromptVersion(agent=agent, version=version, body=body,
                              created_at=datetime.now(timezone.utc), note=note)
        history.append(entry)
        if activate:
            self._active[agent] = version
        return entry

    def active(self, agent: str) -> PromptVersion | None:
        version = self._active.get(agent)
        if version is None:
            return None
        return self.get(agent, version)

    def get(self, agent: str, version: str) -> PromptVersion | None:
        return next(
            (p for p in self._versions.get(agent, []) if p.version == version), None
        )

    def rollback(self, agent: str, to_version: str) -> PromptVersion:
        target = self.get(agent, to_version)
        if target is None:
            raise KeyError(f"no prompt {to_version!r} for {agent}")
        previous = self._active.get(agent)
        self._active[agent] = to_version
        log.warning("rolled %s prompt back from %s to %s", agent, previous, to_version)
        return target

    def history(self, agent: str) -> list[dict]:
        return [
            {"version": p.version, "checksum": p.checksum, "note": p.note,
             "created_at": p.created_at.isoformat(),
             "active": self._active.get(agent) == p.version}
            for p in self._versions.get(agent, [])
        ]

    def fingerprint(self) -> str:
        """One hash covering every active prompt, stored with each run."""
        parts = sorted(
            f"{agent}:{self.get(agent, version).checksum}"
            for agent, version in self._active.items()
            if self.get(agent, version)
        )
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


PROMPTS = PromptRegistry()


def register_prompt(agent: str, body: str, note: str = "") -> PromptVersion:
    """Register `body` as `agent`'s active prompt in the process-wide registry.

    The version *is* the content checksum, so there is nothing to remember to
    bump: any edit is automatically a new version, and re-registering unchanged
    text (a module reload) is a no-op rather than a duplicate history entry.
    """
    probe = PromptVersion(agent=agent, version="", body=body,
                          created_at=datetime.now(timezone.utc))
    version = probe.checksum
    existing = PROMPTS.get(agent, version)
    if existing is not None:
        if PROMPTS.active(agent) is not existing:
            PROMPTS.rollback(agent, version)
        return existing
    return PROMPTS.register(agent, body, version=version, note=note)


# ===========================================================================
# AG-4 / AG-5: timeouts and circuit breakers
# ===========================================================================


class BreakerState(StrEnum):
    CLOSED = "closed"        # normal
    OPEN = "open"            # failing, calls rejected immediately
    HALF_OPEN = "half_open"  # one probe allowed


@dataclass
class CircuitBreaker:
    """Per-agent, per-tool breaker.

    Without one, a dead vendor is retried by five analysts on fifteen symbols
    every cycle: the deadline is consumed by calls that were never going to
    succeed, and the whole cycle degrades because one dependency is down.
    """

    name: str
    failure_threshold: int = 5
    reset_after: timedelta = timedelta(seconds=60)
    half_open_successes: int = 2

    state: BreakerState = BreakerState.CLOSED
    failures: int = 0
    successes: int = 0
    opened_at: datetime | None = None
    rejected: int = 0
    history: list[dict] = field(default_factory=list)

    def _transition(self, state: BreakerState, reason: str) -> None:
        if state is self.state:
            return
        self.history.append({
            "at": datetime.now(timezone.utc).isoformat(),
            "from": self.state.value, "to": state.value, "reason": reason,
        })
        log.warning("circuit %s: %s -> %s (%s)", self.name, self.state.value,
                    state.value, reason)
        self.state = state

    def allows(self, now: datetime | None = None) -> tuple[bool, str | None]:
        now = now or datetime.now(timezone.utc)

        if self.state is BreakerState.OPEN:
            if self.opened_at and now - self.opened_at >= self.reset_after:
                self._transition(BreakerState.HALF_OPEN, "reset window elapsed")
                self.successes = 0
                return True, None
            self.rejected += 1
            return False, f"circuit open for {self.name} - failing fast"

        return True, None

    def record_success(self) -> None:
        if self.state is BreakerState.HALF_OPEN:
            self.successes += 1
            if self.successes >= self.half_open_successes:
                self._transition(BreakerState.CLOSED, "probe succeeded")
                self.failures = 0
        else:
            self.failures = 0

    def record_failure(self, error: str = "") -> None:
        self.failures += 1
        if self.state is BreakerState.HALF_OPEN:
            self.opened_at = datetime.now(timezone.utc)
            self._transition(BreakerState.OPEN, f"probe failed: {error}")
        elif self.failures >= self.failure_threshold:
            self.opened_at = datetime.now(timezone.utc)
            self._transition(BreakerState.OPEN,
                             f"{self.failures} consecutive failures: {error}")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "state": self.state.value, "failures": self.failures,
            "rejected": self.rejected,
            "opened_at": self.opened_at.isoformat() if self.opened_at else None,
        }


class BreakerRegistry:
    def __init__(self) -> None:
        self.breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str, **kwargs) -> CircuitBreaker:
        if name not in self.breakers:
            self.breakers[name] = CircuitBreaker(name=name, **kwargs)
        return self.breakers[name]

    def snapshot(self) -> dict:
        return {name: breaker.to_dict() for name, breaker in self.breakers.items()}

    @property
    def open_circuits(self) -> list[str]:
        return [n for n, b in self.breakers.items() if b.state is BreakerState.OPEN]


async def call_with_timeout(
    name: str, coro_factory: Callable[[], Awaitable[Any]], timeout: float,
    breaker: CircuitBreaker | None = None,
) -> tuple[Any, str | None]:
    """AG-4: a per-call deadline, so one slow tool cannot eat the cycle budget.

    A whole-agent deadline is not enough. An agent making four tool calls with a
    3s budget can spend all of it on the first one and return nothing.
    """
    import asyncio

    if breaker is not None:
        allowed, reason = breaker.allows()
        if not allowed:
            return None, reason

    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(coro_factory(), timeout=timeout)
    except asyncio.TimeoutError:
        elapsed = time.perf_counter() - started
        if breaker is not None:
            breaker.record_failure("timeout")
        return None, f"{name} exceeded its {timeout:.1f}s budget (waited {elapsed:.1f}s)"
    except Exception as exc:
        if breaker is not None:
            breaker.record_failure(str(exc))
        return None, f"{name} failed: {exc}"

    if breaker is not None:
        breaker.record_success()
    return result, None


# ===========================================================================
# AG-7 / AG-9: evidence pack integrity
#
# The functions themselves live in `algo/evidence.py` - they are pure,
# deterministic arithmetic over an EvidencePack, exactly what belongs in the
# algo layer, and `algo/` may not import from `agents/`
# (test_architecture.py::test_deterministic_layers_never_import_the_llm).
# Re-exported here so this module stays the one place other agent code reads
# the whole contract surface from.
# ===========================================================================

from alphadesk.algo.evidence import (  # noqa: E402, F401  (intentional re-exports)
    DEFAULT_FACT_MAX_AGE,
    DEFAULT_PRIORITY,
    EVIDENCE_SCHEMA_VERSION,
    FACT_PRIORITY,
    MAX_FACTS_PER_PACK,
    cap_facts,
    drop_stale_facts,
    evidence_hash,
    fact_priority,
    resolve_conflicting_facts,
)


# ===========================================================================
# AG-6: deterministic replay
# ===========================================================================


@dataclass
class DecisionRecord:
    """Everything needed to reproduce one agent decision."""

    run_id: str
    symbol: str
    agent: str
    evidence_hash: str
    prompt_version: str
    prompt_checksum: str
    model: str
    schema_version: str
    output: dict
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id, "symbol": self.symbol, "agent": self.agent,
            "evidence_hash": self.evidence_hash, "prompt_version": self.prompt_version,
            "prompt_checksum": self.prompt_checksum, "model": self.model,
            "schema_version": self.schema_version, "at": self.at.isoformat(),
        }


@dataclass
class ReplayResult:
    matches: bool
    differences: list[str] = field(default_factory=list)
    original: dict = field(default_factory=dict)
    replayed: dict = field(default_factory=dict)

    @property
    def explanation(self) -> str:
        if self.matches:
            return "identical inputs and identical output - fully reproducible"
        return "; ".join(self.differences)


def replay_decision(record: DecisionRecord, current_pack: Any,
                    current_prompt: PromptVersion | None,
                    current_output: dict | None = None) -> ReplayResult:
    """Can this decision still be reproduced, and if not, what changed?

    Answering "why did it say that in March?" needs the inputs, the prompt and
    the schema of that moment. Any one of them drifting makes the decision
    unexplainable, so each is checked separately.
    """
    differences: list[str] = []

    replay_hash = evidence_hash(current_pack)
    if replay_hash != record.evidence_hash:
        differences.append(
            f"evidence differs (was {record.evidence_hash}, now {replay_hash}) - "
            "the underlying data has changed"
        )

    if current_prompt is not None:
        if current_prompt.version != record.prompt_version:
            differences.append(
                f"prompt version differs (was {record.prompt_version}, "
                f"now {current_prompt.version})"
            )
        elif current_prompt.checksum != record.prompt_checksum:
            differences.append(
                f"prompt {record.prompt_version} was edited in place "
                f"(checksum {record.prompt_checksum} -> {current_prompt.checksum})"
            )

    if record.schema_version != CURRENT_SCHEMA_VERSION:
        differences.append(
            f"stored output uses schema {record.schema_version}, current is "
            f"{CURRENT_SCHEMA_VERSION} - migrate before comparing"
        )

    if current_output is not None and not differences:
        for key in ("score", "stance"):
            if record.output.get(key) != current_output.get(key):
                differences.append(
                    f"{key} differs on identical inputs "
                    f"({record.output.get(key)} -> {current_output.get(key)}) - "
                    "non-determinism in the model"
                )

    return ReplayResult(
        matches=not differences, differences=differences,
        original=record.output, replayed=current_output or {},
    )


# ===========================================================================
# AG-11: dossier claims in the fact-id space
# ===========================================================================


def dossier_to_facts(dossier: Any, start_index: int = 1) -> list[dict]:
    """Map cited dossier claims into `d*` ids so an analyst can cite them.

    Research was previously injected as prose, which meant a claim drawn from it
    could not be cited and was therefore stripped by the validator - the
    dossier's whole contribution was silently discarded.
    """
    if dossier is None:
        return []

    by_path = {}
    for citation in getattr(dossier, "citations", []):
        by_path.setdefault(citation.claim_path, citation)

    facts: list[dict] = []
    index = start_index

    for section in ("bull_case", "bear_case", "red_flags"):
        for position, claim in enumerate(getattr(dossier, section, [])):
            citation = by_path.get(f"{section}[{position}]")
            if citation is None:
                continue        # uncited claims never enter the fact space
            facts.append({
                "id": f"d{index}",
                "metric": f"research:{section}",
                "value": claim,
                "src": f"research.dossier v{dossier.version} via {citation.source_name}",
                "as_of": citation.published_at,
                "source_tier": citation.tier,
            })
            index += 1

    return facts


# ===========================================================================
# AG-10 / AG-12 / AG-13: memory provenance, poisoning and consent
# ===========================================================================


@dataclass
class MemoryProvenance:
    """AG-10/AG-12: where a belief came from, carried with it.

    A memory injected into a prompt without provenance is indistinguishable from
    an assertion, and cannot be audited when it turns out to be wrong.
    """

    memory_id: str
    written_by: str                # always the nightly scorer, never an agent
    derived_from: list[str]        # outcome ids
    evidence_count: int
    first_seen: datetime
    last_confirmed: datetime
    supersedes: str | None = None

    def as_citation(self) -> dict:
        return {
            "src": f"memory.{self.written_by}",
            "as_of": self.last_confirmed.isoformat(),
            "evidence_count": self.evidence_count,
            "derived_from": len(self.derived_from),
        }


POISONING_SIGNALS = {
    "single_source": "every supporting outcome came from one run",
    "rapid_flip": "the belief reversed within a short window",
    "no_provenance": "no supporting outcomes recorded",
    "impossible_confidence": "confidence exceeds what the evidence supports",
}


def detect_memory_poisoning(
    provenance: MemoryProvenance, confidence: float, min_evidence: int = 3,
    flip_window: timedelta = timedelta(days=7),
) -> list[str]:
    """AG-12. Memory compounds: a bad belief is read on every future run.

    These are the shapes a corrupted or manufactured memory takes.
    """
    problems: list[str] = []

    if not provenance.derived_from:
        problems.append(POISONING_SIGNALS["no_provenance"])
    if provenance.evidence_count < min_evidence:
        problems.append(
            f"only {provenance.evidence_count} supporting observations "
            f"(need {min_evidence})"
        )
    if len(set(provenance.derived_from)) == 1 and provenance.evidence_count > 1:
        problems.append(POISONING_SIGNALS["single_source"])

    if provenance.supersedes and (
        provenance.last_confirmed - provenance.first_seen
    ) < flip_window:
        problems.append(POISONING_SIGNALS["rapid_flip"])

    # Confidence cannot outrun the evidence behind it.
    ceiling = min(0.9, 0.4 + 0.1 * provenance.evidence_count)
    if confidence > ceiling + 1e-9:
        problems.append(
            f"confidence {confidence:.2f} exceeds the {ceiling:.2f} supported by "
            f"{provenance.evidence_count} observations"
        )

    return problems


class ConsentScope(StrEnum):
    NONE = "none"
    EXPLICIT_ONLY = "explicit_only"      # only what the user typed
    BEHAVIOURAL = "behavioural"          # plus inferred from actions


@dataclass
class UserMemoryConsent:
    """AG-13: inferring preferences from behaviour is profiling.

    Doing it silently is the problem, not doing it at all - so nothing is
    inferred until the user has said which scope they accept, and the default
    is none.
    """

    user_id: str
    scope: ConsentScope = ConsentScope.NONE
    granted_at: datetime | None = None
    withdrawn_at: datetime | None = None

    @property
    def active(self) -> bool:
        return self.scope is not ConsentScope.NONE and self.withdrawn_at is None

    def permits(self, source: str) -> tuple[bool, str | None]:
        if not self.active:
            return False, "no consent on file for user memory"
        if source == "explicit":
            return True, None
        if source == "inferred" and self.scope is not ConsentScope.BEHAVIOURAL:
            return False, (
                "consent covers explicit preferences only - behavioural inference "
                "was not agreed"
            )
        return True, None

    def grant(self, scope: ConsentScope) -> None:
        self.scope = scope
        self.granted_at = datetime.now(timezone.utc)
        self.withdrawn_at = None

    def withdraw(self) -> None:
        self.withdrawn_at = datetime.now(timezone.utc)
        self.scope = ConsentScope.NONE


class ConsentRegistry:
    def __init__(self) -> None:
        self.consents: dict[str, UserMemoryConsent] = {}

    def get(self, user_id: str) -> UserMemoryConsent:
        return self.consents.setdefault(user_id, UserMemoryConsent(user_id=user_id))

    def may_write(self, user_id: str, source: str) -> tuple[bool, str | None]:
        return self.get(user_id).permits(source)

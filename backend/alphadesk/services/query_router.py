"""The deterministic router (QUERY_ROUTING §7, H6).

`route(plan, data)` is a pure function: the same plan and the same data availability give the same
`Pipeline`, byte for byte. It decides WHICH scoring profile ranks the list, which extra gates apply,
what the list is ordered by, and what the research step should ask. It executes nothing: filtering,
ranking and gating stay in `query_reader.resolve_reading` and `services/cycle.py`.

Order of operations (§7.1): refuse -> check data -> pick the base profile (preset, else size band,
else default) -> blend tilts -> apply the horizon -> attach the gates -> hash.

Nothing here reads a clock, a random number or the network, and nothing a model returned can reach
it except through the catalogue-validated `QueryPlan`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from alphadesk.algo import dividend as _dividend  # noqa: F401  (registers the dividend profile)
from alphadesk.algo import new_listing as _new_listing  # noqa: F401  (registers the startup profile)
from alphadesk.algo import presets as _presets  # noqa: F401  (registers the presets' profiles)
from alphadesk.algo import profiles as P
from alphadesk.algo import size_profiles as S
from alphadesk.algo import turnaround as _turnaround  # noqa: F401  (registers the turnaround profile)
from alphadesk.compute.indicators import SHORT_HISTORY_MIN_BARS
from alphadesk.domain import concepts as C

# Removed by no concept: the forensic veto, surveillance / circuit bands, the publication readiness
# gate and the kill switch. A pipeline that lacks one is a bug the tests look for.
ALWAYS_ON_GATES = ("forensic_veto", "surveillance_circuit", "readiness", "kill_switch")
MAX_TILTS = 2


@dataclass(frozen=True)
class DataAvailability:
    """What the running system can actually supply. The router never assumes a field exists."""

    available: frozenset[str]
    reasons: dict[str, str] = field(default_factory=dict)

    def missing(self, needs: frozenset[str]) -> str | None:
        for token in sorted(needs - self.available):
            return self.reasons.get(token, f"needs {token.replace('_', ' ')}")
        return None


@dataclass(frozen=True)
class Pipeline:
    text: str
    plan_hash: str
    applied: tuple[str, ...]
    ignored: tuple[dict, ...]
    unavailable: tuple[dict, ...]
    conflicts: tuple[str, ...]
    refusal: str | None
    profile: P.Profile | None
    order_by: str | None                       # "ranker" (today's order) | "profile_score"
    size_band: str | None
    preset: str | None
    tilts: tuple[str, ...]
    horizon: str
    eligibility: tuple[str, ...]
    secondary_eligibility: tuple[str, ...]
    gates: tuple[str, ...]
    research_questions: tuple[str, ...]
    ranked_for: str
    # Fewest bars of history a name needs to be ranked under this pipeline; None = the default 210.
    min_history_bars: int | None = None

    @property
    def read_as(self) -> str:
        return self.text

    def to_dict(self) -> dict:
        return {
            "text": self.text, "plan_hash": self.plan_hash, "applied": list(self.applied),
            "ignored": list(self.ignored), "unavailable": list(self.unavailable),
            "conflicts": list(self.conflicts), "refusal": self.refusal,
            "profile": None if self.profile is None else {
                "id": self.profile.id, "weights": dict(sorted(self.profile.weights.items())),
                "source": self.profile.source},
            "order_by": self.order_by, "size_band": self.size_band, "preset": self.preset,
            "tilts": list(self.tilts), "horizon": self.horizon,
            "eligibility": list(self.eligibility),
            "secondary_eligibility": list(self.secondary_eligibility),
            "gates": list(self.gates), "research_questions": list(self.research_questions),
            "ranked_for": self.ranked_for, "min_history_bars": self.min_history_bars,
        }

    @property
    def pipeline_hash(self) -> str:
        return "sha256:" + C.canonical_hash(self.to_dict())


def _refusal(plan: C.QueryPlan, why: str, ignored: list[dict]) -> Pipeline:
    return Pipeline(
        text=plan.text, plan_hash=plan.plan_hash, applied=(), ignored=tuple(ignored),
        unavailable=(), conflicts=(), refusal=why, profile=None, order_by=None, size_band=None,
        preset=None, tilts=(), horizon="intraday", eligibility=(), secondary_eligibility=(),
        gates=(), research_questions=(), ranked_for="refused")


def route(plan: C.QueryPlan, data: DataAvailability) -> Pipeline:
    ignored: list[dict] = [i.to_dict() for i in plan.ignored]
    known: list[tuple[C.ConceptUse, C.Concept]] = []
    for use in plan.concepts:
        concept = C.CATALOGUE.get(use.id)
        if concept is None or concept.status != "exists":
            ignored.append({"text": use.id, "why": "not a concept in the catalogue"})
        else:
            known.append((use, concept))

    # 2. Refusals first: understood and declined, never searched.
    for _, concept in known:
        if concept.refuses:
            return _refusal(plan, concept.refuses, ignored)

    # 3. Data check: a concept whose data is missing is unavailable, not applied.
    usable: list[tuple[C.ConceptUse, C.Concept]] = []
    unavailable: list[dict] = []
    for use, concept in known:
        why = data.missing(concept.requires)
        if why is None:
            usable.append((use, concept))
        else:
            unavailable.append({"id": concept.id, "why": why})

    horizon = "swing"
    horizons = [c for _, c in usable if c.kind == "horizon"]
    if horizons:
        horizon = horizons[0].id.split(".", 1)[1]
        ignored += [{"text": c.id, "why": f"the query already asked for horizon.{horizon}"}
                    for c in horizons[1:]]

    tilts: list[str] = []
    for _, c in (uc for uc in usable if uc[1].kind == "tilt"):
        if horizon == "long" and c.technical:
            ignored.append({"text": c.id, "why": f"{c.id.split('.', 1)[1]} is a short-term signal; "
                                                  "it does not apply to a long horizon"})
        elif len(tilts) >= MAX_TILTS:
            ignored.append({"text": c.id, "why": f"at most {MAX_TILTS} tilts combine"})
        elif c.id not in tilts:
            tilts.append(c.id)

    presets = [c for _, c in usable if c.kind == "preset"]
    primary = presets[0] if presets else None
    secondary = presets[1:]

    band: str | None = None
    for use, c in usable:
        if c.id == "filter.size":
            band = use.params.get("band")

    conflicts: list[str] = []
    if primary is not None and P.PRESET_PROFILES.get(primary.profile or primary.id) is not None:
        base = P.PRESET_PROFILES[primary.profile or primary.id]
    elif band is not None:
        base = S.SIZE_PROFILES[band]
    else:
        base = P.DEFAULT_PROFILE
    if primary is not None and band is not None:
        conflicts.append(f"size: {band} cap by your request; the {primary.id.split('.', 1)[1]} "
                         "preset's own size rule is overridden and its safety rules stay")
    if secondary:
        conflicts.append(f"{secondary[0].id} is secondary: its eligibility applies, its profile does not")

    if base.sleeve_spec is not None and tilts:
        # A tilt reweights the default five sleeves; this profile has its own, so a tilt has nothing
        # to act on. Said, not silently dropped.
        for t in tilts:
            ignored.append({"text": t, "why": f"{t.split('.', 1)[1]} does not apply to the "
                                              f"{base.id.split('.', 1)[1]} profile, which has its own sleeves"})
        tilts = []
    profile = P.build_profile(base, tilts, horizon)
    # A plain sector query ("top 10 chemical") used to keep the ranker's order, which H1 measured as
    # ~99% technical score: the sector's sleeves (bank P/B, internet price/sales...) never touched
    # the order. When the sectors asked for share ONE sleeve group, the list is ordered by the
    # default weights over each name's own sector sleeves. Sectors spanning groups ('healthcare' =
    # pharma + hospitals) or an industry filter keep the ranker: no single sleeve set fits them.
    sectors = [use.params.get("name") for use, c in usable if c.id == "filter.sector"]
    industries = [use for use, c in usable if c.id == "filter.industry"]
    groups = {P.sector_group(s) for s in sectors}
    sector_group = (next(iter(groups)) if sectors and not industries and len(groups) == 1
                    and None not in groups else None)
    unchanged = (base is P.DEFAULT_PROFILE and not tilts and horizon == "swing"
                 and sector_group is None)
    gates = list(ALWAYS_ON_GATES) + ([f"size_gate:{band}"] if band else [])

    questions: list[str] = []
    for _, c in usable:
        for q in c.research_questions:
            if q not in questions:
                questions.append(q)

    return Pipeline(
        text=plan.text, plan_hash=plan.plan_hash,
        applied=tuple(c.id for _, c in usable if not (c.kind == "tilt" and c.id not in tilts)),
        ignored=tuple(ignored), unavailable=tuple(unavailable), conflicts=tuple(conflicts),
        refusal=None, profile=profile, order_by="ranker" if unchanged else "profile_score",
        size_band=band, preset=primary.id if primary else None, tilts=tuple(tilts), horizon=horizon,
        eligibility=tuple(primary.eligibility) if primary else (),
        secondary_eligibility=tuple(e for c in secondary for e in c.eligibility),
        gates=tuple(gates), research_questions=tuple(questions),
        ranked_for=_ranked_for(base, tilts, horizon,
                               # Named only where they are used: a profile with its own sleeves
                               # (startup, dividend, turnaround) never reads the sector's.
                               sleeves=(" + ".join(dict.fromkeys(sectors))
                                        if sector_group and base.sleeve_spec is None else None)),
        min_history_bars=(max(primary.min_history_bars, SHORT_HISTORY_MIN_BARS)
                          if primary is not None and primary.min_history_bars else None))


def _ranked_for(base: P.Profile, tilts: list[str], horizon: str, sleeves: str | None = None) -> str:
    if base is P.DEFAULT_PROFILE:
        parts = ["default weights"]
    else:
        parts = [base.id.split(".", 1)[-1] + " profile"]
    if sleeves:
        parts.append(f"{sleeves} sector sleeves")
    if tilts:
        parts.append("tilted to " + " + ".join(t.split(".", 1)[1] for t in tilts))
    if horizon != "swing":
        parts.append(f"{horizon} horizon")
    return ", ".join(parts)

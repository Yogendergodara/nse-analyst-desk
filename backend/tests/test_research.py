"""Research agent tests (P2b).

Open-ended source material is where hallucination is most likely, so most of
these target the citation guard rather than the drafting.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from alphadesk.agents.research import (
    Document, ResearchAgent, SourceTier, diff_dossiers, enforce_citations,
    tier_of,
)


def _now():
    return datetime.now(timezone.utc)


def _docs() -> list[Document]:
    return [
        Document(id="d1", title="Q2 results beat estimates, margin expansion guided",
                 source="NSE announcements", url="https://nse/1",
                 published_at=_now() - timedelta(days=10),
                 text="Revenue grew and management guides for margin expansion next year."),
        Document(id="d2", title="Brokerage downgrade on valuation",
                 source="Moneycontrol", url="https://mc/2",
                 published_at=_now() - timedelta(days=20),
                 text="Analysts see a miss on volumes and cut the rating; decline expected."),
        Document(id="d3", title="Promoter pledge rises to 22%",
                 source="NSE announcements", url="https://nse/3",
                 published_at=_now() - timedelta(days=5),
                 text="Promoter pledge increased, a governance concern for minority holders."),
    ]


class _Provider:
    def __init__(self, docs): self.docs = docs
    def fetch(self, symbol, limit=12): return self.docs[:limit]


# ------------------------------------------------------------------ tiering


def test_filings_outrank_media_which_outranks_blogs():
    assert tier_of("NSE announcements") == SourceTier.FILING
    assert tier_of("Concall transcript") == SourceTier.FILING
    assert tier_of("Moneycontrol") == SourceTier.MEDIA
    assert tier_of("some random blog") == SourceTier.OTHER
    assert tier_of("") == SourceTier.OTHER


# ------------------------------------------------------------------ citations


def test_uncited_claims_are_stripped():
    """FR-317 - the guard that keeps research from becoming fiction."""
    docs = {d.id: d for d in _docs()}
    kept, cites, stripped = enforce_citations(
        [
            {"claim": "Margins are guided higher", "cites": ["d1"]},
            {"claim": "The CEO is about to resign", "cites": []},
            {"claim": "Revenue will double next year", "cites": ["d99"]},
        ],
        docs, "bull_case",
    )
    assert kept == ["Margins are guided higher"]
    assert len(stripped) == 2
    assert "The CEO is about to resign" in stripped
    assert "Revenue will double next year" in stripped, "a fabricated doc id must not pass"
    assert len(cites) == 1 and cites[0].source_name == "NSE announcements"


def test_citations_record_the_source_tier():
    docs = {d.id: d for d in _docs()}
    _, cites, _ = enforce_citations(
        [{"claim": "a", "cites": ["d1"]}, {"claim": "b", "cites": ["d2"]}], docs, "bull_case"
    )
    assert {c.tier for c in cites} == {SourceTier.FILING, SourceTier.MEDIA}


def test_claim_paths_are_stable_and_indexed():
    docs = {d.id: d for d in _docs()}
    kept, cites, _ = enforce_citations(
        [{"claim": "a", "cites": ["d1"]}, {"claim": "b", "cites": ["d2"]}], docs, "bear_case"
    )
    assert [c.claim_path for c in cites] == ["bear_case[0]", "bear_case[1]"]


def test_empty_claim_text_is_ignored():
    docs = {d.id: d for d in _docs()}
    kept, _, stripped = enforce_citations([{"claim": "   ", "cites": ["d1"]}], docs, "bull_case")
    assert kept == [] and stripped == []


# ------------------------------------------------------------------ agent


async def test_dossier_is_produced_without_an_llm():
    dossier = await ResearchAgent(_Provider(_docs())).research("TCS")
    assert dossier.symbol == "TCS"
    assert dossier.version == 1
    assert dossier.generated_by == "algo"
    assert dossier.bull_case and dossier.bear_case
    assert dossier.quality_score > 0


async def test_every_stored_claim_has_a_citation():
    dossier = await ResearchAgent(_Provider(_docs())).research("TCS")
    cited_paths = {c.claim_path for c in dossier.citations}
    for i in range(len(dossier.bull_case)):
        assert f"bull_case[{i}]" in cited_paths
    for i in range(len(dossier.bear_case)):
        assert f"bear_case[{i}]" in cited_paths


async def test_governance_flag_is_surfaced():
    dossier = await ResearchAgent(_Provider(_docs())).research("TCS")
    assert any("pledge" in f.lower() for f in dossier.red_flags)


async def test_no_documents_yields_an_honest_empty_dossier():
    dossier = await ResearchAgent(_Provider([])).research("UNKNOWN")
    assert dossier.quality_score == 0.0
    assert dossier.bull_case == [] and dossier.bear_case == []
    assert "no view" in dossier.thesis.lower()


async def test_versions_increment_per_symbol():
    agent = ResearchAgent(_Provider(_docs()))
    assert (await agent.research("TCS")).version == 1
    assert (await agent.research("TCS")).version == 2
    assert (await agent.research("INFY")).version == 1


async def test_dossier_expires():
    dossier = await ResearchAgent(_Provider(_docs())).research("TCS")
    assert not dossier.is_stale
    assert (dossier.expires_at - dossier.generated_at).days == 30


# ------------------------------------------------------------------ quality


def test_quality_rewards_filings_over_blogs():
    blogs = [
        Document(id=f"b{i}", title="opinion", source="some blog", url="u",
                 published_at=_now(), text="chatter about growth")
        for i in range(3)
    ]

    async def _run(docs):
        return await ResearchAgent(_Provider(docs)).research("TCS")

    import asyncio

    from_filings = asyncio.run(_run(_docs()))
    from_blogs = asyncio.run(_run(blogs))
    assert from_filings.quality_score > from_blogs.quality_score


def test_quality_penalises_stale_sources():
    fresh = _docs()
    stale = [
        Document(id=d.id, title=d.title, source=d.source, url=d.url,
                 published_at=_now() - timedelta(days=700), text=d.text)
        for d in fresh
    ]

    import asyncio

    a = asyncio.run(ResearchAgent(_Provider(fresh)).research("TCS"))
    b = asyncio.run(ResearchAgent(_Provider(stale)).research("TCS"))
    assert a.quality_score > b.quality_score


# ------------------------------------------------------------------ diffing


async def test_diff_flags_a_new_red_flag_as_material():
    agent = ResearchAgent(_Provider(_docs()[:2]))       # no pledge document
    old = await agent.research("TCS")

    agent.provider = _Provider(_docs())                  # pledge document appears
    new = await agent.research("TCS")

    delta = diff_dossiers(old, new)
    assert delta["from_version"] == 1 and delta["to_version"] == 2
    assert delta["material"] is True
    assert delta["red_flags"]["added"]


async def test_diff_of_identical_dossiers_is_not_material():
    agent = ResearchAgent(_Provider(_docs()))
    a = await agent.research("TCS")
    b = await agent.research("TCS")
    assert diff_dossiers(a, b)["material"] is False

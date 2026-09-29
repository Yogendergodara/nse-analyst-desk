"""Company industry tags: read once from the company's own disclosure, stored, reviewable (P-9).

Sector labels are too coarse - many chemical makers sit under "Materials". An LLM reads each
company's business description once and tags its industries, and a tag counts only if it
quotes the disclosure verbatim. Tags are stored, so a query is a lookup, not a model call.

NOT verified against a real model: whether real tags are accurate.
"""

from __future__ import annotations

import asyncio

from alphadesk.data.company_tags import CompanyTagger, CompanyTags, tag_universe
from alphadesk.data.store import MemoryStore

DESCRIPTION = (
    "Aarti Industries is a leading manufacturer of specialty chemicals and agrochemical "
    "intermediates, serving pharmaceutical, polymer and dye customers worldwide."
)
QUOTE = "a leading manufacturer of specialty chemicals and agrochemical intermediates"


class _LLM:
    def __init__(self, reply=None, enabled=True, error=None):
        self.reply, self.enabled, self.error, self.calls = reply, enabled, error, 0

    async def complete_json(self, **kw):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply, 3


def _tag(reply, description=DESCRIPTION, **kw):
    tagger = CompanyTagger(llm_factory=lambda: _LLM(reply, **kw))
    return asyncio.run(tagger.tag("AARTIIND", "Aarti", description))


def test_a_tag_with_a_verbatim_quote_is_accepted_and_normalised():
    result = _tag({"tags": ["Specialty Chemicals", " agrochemicals "], "quote": QUOTE})
    assert result.tag is not None
    assert result.tag.tags == ["specialty chemicals", "agrochemicals"]
    assert result.tag.quote == QUOTE and result.tag.symbol == "AARTIIND"


def test_the_quote_is_matched_ignoring_case_and_whitespace():
    result = _tag({"tags": ["specialty chemicals"], "quote": QUOTE.upper().replace(" ", "  ")})
    assert result.tag is not None


def test_a_quote_that_is_not_in_the_disclosure_is_rejected():
    """No invented evidence: the model may not make up what the company said."""
    result = _tag({"tags": ["specialty chemicals"],
                   "quote": "a global leader in rocket propellant manufacturing"})
    assert result.tag is None and "quote" in result.reason


def test_a_token_quote_is_rejected():
    result = _tag({"tags": ["specialty chemicals"], "quote": "chemicals"})
    assert result.tag is None


def test_no_usable_tags_means_not_tagged():
    assert _tag({"tags": [], "quote": QUOTE}).tag is None
    assert _tag({"tags": [None, 3, ""], "quote": QUOTE}).tag is None
    assert _tag({"quote": QUOTE}).tag is None


def test_tags_are_capped_and_length_bounded():
    result = _tag({"tags": [f"tag {i}" for i in range(9)] + ["x" * 80], "quote": QUOTE})
    assert len(result.tag.tags) == 5 and all(len(t) <= 40 for t in result.tag.tags)


def test_a_missing_description_or_a_dead_model_tags_nothing_and_says_why():
    assert _tag({"tags": ["x"], "quote": QUOTE}, description="").tag is None
    assert _tag(None, enabled=False).tag is None
    assert _tag(None, error=RuntimeError("down")).tag is None
    assert _tag("not json").tag is None


def test_a_company_that_is_already_tagged_costs_no_model_call():
    class _Adapter:
        def business_summary(self, symbol):
            return DESCRIPTION

    store = MemoryStore()
    tags = CompanyTags(store)
    llm = _LLM({"tags": ["specialty chemicals"], "quote": QUOTE})
    tagger = CompanyTagger(llm_factory=lambda: llm)

    first = asyncio.run(tag_universe(_Adapter(), tagger, tags, ["AARTIIND"]))
    second = asyncio.run(tag_universe(_Adapter(), tagger, tags, ["AARTIIND"]))

    assert first["tagged"] == 1 and second["skipped_existing"] == 1 and llm.calls == 1


def test_tag_universe_counts_each_outcome_and_survives_a_bad_symbol():
    class _Adapter:
        def business_summary(self, symbol):
            if symbol == "BOOM":
                raise ConnectionError("vendor")
            return None if symbol == "NODESC" else DESCRIPTION

    tags = CompanyTags(MemoryStore())
    tagger = CompanyTagger(llm_factory=lambda: _LLM({"tags": ["x tag"], "quote": QUOTE}))
    out = asyncio.run(tag_universe(_Adapter(), tagger, tags, ["AARTIIND", "NODESC", "BOOM"]))

    assert out == {"tagged": 1, "skipped_existing": 0, "no_description": 1,
                   "rejected": 0, "failed": 1}


def test_tags_survive_a_restart_and_form_the_vocabulary():
    store = MemoryStore()
    tags = CompanyTags(store)
    result = _tag({"tags": ["specialty chemicals", "agrochemicals"], "quote": QUOTE})
    asyncio.run(tags.save(result.tag))

    reloaded = CompanyTags(store)
    assert asyncio.run(reloaded.load()) == 1
    assert reloaded.tags_for("AARTIIND") == ["specialty chemicals", "agrochemicals"]
    assert reloaded.vocabulary() == ["agrochemicals", "specialty chemicals"]
    assert reloaded.index() == {"AARTIIND": ["specialty chemicals", "agrochemicals"]}


def test_an_unreachable_store_degrades_to_no_tags():
    class _Broken(MemoryStore):
        async def get_company_tags(self):
            raise ConnectionError("db down")

    assert asyncio.run(CompanyTags(_Broken()).load()) == 0


def test_the_tagging_prompt_is_versioned():
    from alphadesk.agents import contracts

    assert contracts.PROMPTS.active("company_tagger") is not None


def test_the_cli_offers_the_tagging_job():
    import pathlib

    import alphadesk.cli_extra as cli_extra

    assert "tag_companies" in pathlib.Path(cli_extra.__file__).read_text(encoding="utf-8")

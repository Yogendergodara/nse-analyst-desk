"""The research dossier reaches the recommendation cycle (GAPS AG-11, R-7).

`dossier_to_facts` was correct, tested, and called by nothing: `services/cycle.py`
had no reference to a dossier at all, so a user could generate a cited dossier and
it influenced nothing. These run the cycle and look at what the analysts were
actually handed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research import Citation, Dossier
from alphadesk.services import cycle


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 60)


@pytest.fixture(scope="module")
def baseline(adapter):
    return asyncio.run(cycle.run_cycle(adapter))


def _dossier(symbol: str, *, age_days: int = 2, cited: tuple[int, ...] = (0, 1),
             valid_days: int = 365) -> Dossier:
    generated = datetime.now(timezone.utc) - timedelta(days=age_days)
    claims = ["Order book up 30% year on year", "Margin guidance cut for next quarter"]
    return Dossier(
        symbol=symbol, version=1, generated_at=generated,
        expires_at=generated + timedelta(days=valid_days), trigger="on_demand",
        bull_case=[claims[0]], bear_case=[claims[1]],
        citations=[
            Citation(claim_path=path, doc_id=f"doc{i}", source_name="Company filing",
                     source_url=f"https://example.test/{i}", published_at=generated, tier=1)
            for i, path in enumerate(["bull_case[0]", "bear_case[0]"]) if i in cited
        ],
    )


def _run(adapter, dossiers):
    return asyncio.run(cycle.run_cycle(adapter, dossiers=dossiers))


def _facts(result, symbol, agent):
    for row in result.decision_audit:
        if row["symbol"] == symbol and row["agent"] == agent:
            return row["evidence"]["facts"]
    raise AssertionError(f"no stored evidence for {symbol}/{agent}")


def test_a_cited_dossier_claim_reaches_the_fundamental_and_news_analysts(adapter, baseline):
    """The gap: the dossier had no path into the cycle at all."""
    symbol = baseline.picks[0].symbol
    result = _run(adapter, {symbol: _dossier(symbol)})

    for agent in ("fundamental", "news"):
        research = [f for f in _facts(result, symbol, agent) if f["metric"].startswith("research:")]
        assert {f["metric"] for f in research} == {"research:bull_case", "research:bear_case"}
        assert all(f["id"].startswith("d") for f in research), "citable in the d* id space"
    assert result.agent_stats["dossiers"]["used"][symbol] == 2


def test_technical_and_risk_analysts_do_not_see_research(adapter, baseline):
    """The permission matrix is enforced at the data level; a dossier is not a
    licence to widen it."""
    symbol = baseline.picks[0].symbol
    result = _run(adapter, {symbol: _dossier(symbol)})

    for agent in ("technical", "risk", "macro"):
        assert not [f for f in _facts(result, symbol, agent) if f["metric"].startswith("research:")]


def test_an_uncited_claim_never_enters_the_pack(adapter, baseline):
    symbol = baseline.picks[0].symbol
    result = _run(adapter, {symbol: _dossier(symbol, cited=(0,))})

    metrics = [f["metric"] for f in _facts(result, symbol, "fundamental")
               if f["metric"].startswith("research:")]
    assert metrics == ["research:bull_case"]


def test_a_dossier_too_old_for_the_horizon_is_not_used_and_the_cycle_says_so(adapter, baseline):
    """R-7: a swing view resting on a six-month-old dossier."""
    symbol = baseline.picks[0].symbol
    result = _run(adapter, {symbol: _dossier(symbol, age_days=200)})

    assert not [f for f in _facts(result, symbol, "fundamental") if f["metric"].startswith("research:")]
    skipped = result.agent_stats["dossiers"]["skipped"]
    assert symbol in skipped and "200 days old" in skipped[symbol]


def test_an_expired_dossier_is_not_used_and_the_cycle_says_so(adapter, baseline):
    symbol = baseline.picks[0].symbol
    result = _run(adapter, {symbol: _dossier(symbol, age_days=10, valid_days=5)})

    assert not [f for f in _facts(result, symbol, "fundamental") if f["metric"].startswith("research:")]
    assert "expired" in result.agent_stats["dossiers"]["skipped"][symbol]


def test_a_dossier_for_one_stock_leaves_every_other_stocks_evidence_identical(adapter, baseline):
    """The null: nothing about another symbol's research may leak into this
    symbol's pack. Compared by content hash, which is what replay trusts."""
    target, other = baseline.picks[0].symbol, baseline.picks[1].symbol
    result = _run(adapter, {other: _dossier(other)})

    before = {(r["symbol"], r["agent"]): r["evidence_hash"] for r in baseline.decision_audit}
    for row in result.decision_audit:
        if row["symbol"] == target:
            assert row["evidence_hash"] == before[(target, row["agent"])]


def test_no_dossiers_is_the_old_behaviour(adapter, baseline):
    result = _run(adapter, None)
    assert result.agent_stats["dossiers"] == {"used": {}, "skipped": {}}
    assert [p.symbol for p in result.picks] == [p.symbol for p in baseline.picks]


def test_the_api_hands_its_dossiers_to_both_cycle_entry_points():
    """`run_cycle(dossiers=...)` is only real if the app passes them. Both the
    main analysis and the themed one go through here; forgetting one leaves a
    dossier that works for Top 10 and is silently ignored for a themed search."""
    import pathlib

    source = (pathlib.Path(cycle.__file__).parents[1] / "api" / "app.py").read_text(encoding="utf-8")
    assert source.count("run_cycle(") == 2
    assert source.count('dossiers=STATE.get("dossiers")') == 2

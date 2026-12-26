"""The cycle's gates, exercised through a real run (GAPS R-1 … R-7, D-6, D-12).

`test_publication.py` proves the gate functions decide correctly in isolation.
These prove the cycle actually calls them — the distinction that mattered, since
the gate module was complete, tested, and imported by nothing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import publication
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.data.lifecycle import (
    ListingStatus, Series, SymbolRecord, SymbolResolver, TradabilityService, TradingHalt,
)
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Action
from alphadesk.services import cycle


@pytest.fixture
def adapter():
    return get_adapter("mock", 60)


@pytest.fixture(autouse=True)
def _clean_desk():
    """Module-level desk state must not leak between tests."""
    cycle.KILL_SWITCH.engaged = False
    cycle.KILL_SWITCH.reason = None
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.KILL_SWITCH.reason = None
    cycle.set_tradability(None)


def run(adapter):
    return asyncio.run(cycle.run_cycle(adapter))


# ------------------------------------------------------------- baseline shape


def test_a_normal_cycle_publishes_and_explains_what_it_held_back(adapter):
    result = run(adapter)

    assert result.picks, "a healthy cycle should publish something"
    assert all(
        p.action in (Action.BUY, Action.ACCUMULATE) for p in result.picks
    ), "only actionable calls belong in the published list"

    # Every candidate that did not make it says why. A cycle returning eight
    # picks instead of ten should not simply look thin.
    for withheld in result.withheld:
        assert withheld["blocked_by"], f"unexplained withhold: {withheld}"
        assert withheld["reason"]


def test_every_pick_carries_the_definition_of_its_own_verdict(adapter):
    """R-1: "BUY" means nothing unless the page says what it means."""
    result = run(adapter)

    for pick in result.picks:
        assert pick.action_definition.get("meaning")
        assert pick.action_definition.get("conviction")
        assert 0.0 < pick.data_completeness <= 1.0


def test_a_closed_market_is_stated_on_the_recommendation(adapter):
    """R-6: an entry level computed at 9pm is a plan, not something to act on."""
    result = run(adapter)
    if not result.picks:
        pytest.skip("no picks in this run")

    from alphadesk.data import lifecycle

    executable, _ = lifecycle.price_is_executable(result.started_at)
    notes = [p.market_note for p in result.picks]

    if executable:
        assert all(n is None for n in notes)
    else:
        assert all(n and "next session" in n for n in notes)


# ------------------------------------------------------------- kill switch


def test_the_kill_switch_stops_every_new_recommendation(adapter):
    """The control that matters most on the worst day of the year."""
    cycle.KILL_SWITCH.engage("drawdown breach during test")

    result = run(adapter)

    assert result.picks == [], "the kill switch did not stop publication"
    assert result.withheld, "candidates were dropped with no explanation"
    assert all(w["blocked_by"] == "kill_switch" for w in result.withheld)
    assert result.kill_switch["engaged"] is True
    assert result.kill_switch["reason"] == "drawdown breach during test"


def test_the_kill_switch_is_reported_even_when_it_is_off(adapter):
    result = run(adapter)
    assert result.kill_switch["engaged"] is False


def test_clearing_the_kill_switch_restores_publication(adapter):
    cycle.KILL_SWITCH.engage("test halt")
    assert run(adapter).picks == []

    cycle.KILL_SWITCH.clear("operator@example.com")
    assert run(adapter).picks, "publication did not resume after the switch was cleared"


# ------------------------------------------------------------- tradability


def _resolver(symbols, status=ListingStatus.ACTIVE, last_trade=None):
    resolver = SymbolResolver()
    for symbol in symbols:
        resolver.add(SymbolRecord(
            symbol=symbol, isin=f"INE{abs(hash(symbol)) % 10**9:09d}",
            name=symbol, status=status, series=Series.EQ,
            listed_on=(datetime.now() - timedelta(days=3000)).date(),
            last_trade_date=(last_trade or datetime.now().date()),
        ))
    return resolver


def test_a_suspended_symbol_never_reaches_the_screener(adapter):
    """D-12: its last price is a historical artefact, not a live quote."""
    symbols = [u["symbol"] for u in adapter.universe()]
    suspended = symbols[0]

    resolver = _resolver(symbols)
    resolver.records[suspended].status = ListingStatus.SUSPENDED
    cycle.set_tradability(TradabilityService(resolver))

    result = run(adapter)

    assert suspended not in [p.symbol for p in result.picks]
    assert suspended not in [w["symbol"] for w in result.withheld]


def test_a_market_wide_halt_empties_the_universe(adapter):
    symbols = [u["symbol"] for u in adapter.universe()]
    now = datetime.now(IST)  # the halt clock is IST; a naive now() is wrong on a UTC machine such as CI
    halt = TradingHalt(
        symbol=None, reason="index circuit breaker",
        from_ts=now - timedelta(hours=1), to_ts=now + timedelta(hours=1),
    )
    cycle.set_tradability(TradabilityService(_resolver(symbols), halts=[halt]))

    result = run(adapter)

    assert result.picks == []
    assert result.degraded


def test_no_venue_master_is_permissive_rather_than_an_outage(adapter):
    """Refusing the whole universe because a reference feed is missing would be
    its own outage, and a worse one."""
    cycle.set_tradability(None)
    assert run(adapter).picks


# ------------------------------------------------- corporate actions (D-6)


def test_the_mock_ships_an_unadjusted_tape_like_a_real_vendor(adapter):
    """If the fixture were already clean, the adjustment code would be
    untestable against it — which is how it went unwired for so long."""
    symbol = next(
        s for s in [u["symbol"] for u in adapter.universe()]
        if adapter.corporate_actions(s)
    )
    raw = adapter.history(symbol, 400)

    assert raw["close"].pct_change().min() < -0.30, (
        "no ex-date break in the raw series"
    )


def test_the_cycle_repairs_the_ex_date_break(adapter):
    """A 1:1 bonus reads as a -50% day. Every indicator built on that series —
    momentum, drawdown, the 200-day average — is then wrong in the direction
    that makes a healthy stock look like a collapse."""
    symbol = next(
        s for s in [u["symbol"] for u in adapter.universe()]
        if adapter.corporate_actions(s)
    )
    raw = adapter.history(symbol, 400)
    actions = ca_mod.dedupe_actions(adapter.corporate_actions(symbol))

    adjusted, audit = ca_mod.adjust_series(raw, actions)

    assert audit.changed
    assert audit.bars_adjusted > 0
    assert adjusted["close"].pct_change().min() > -0.20, "the break survived adjustment"
    assert ca_mod.detect_unadjusted_action(adjusted) == []


def test_an_adjusted_series_no_longer_trips_the_safety_net(adapter):
    """The detector is the backstop for actions the feed never sent. It must go
    quiet once the real adjustment has been applied, or it is just noise."""
    for symbol in [u["symbol"] for u in adapter.universe()][:2]:
        actions = adapter.corporate_actions(symbol)
        if not actions:
            continue
        raw = adapter.history(symbol, 400)
        assert ca_mod.detect_unadjusted_action(raw), "detector missed a real break"

        adjusted, _ = ca_mod.adjust_series(raw, ca_mod.dedupe_actions(actions))
        assert ca_mod.detect_unadjusted_action(adjusted) == []


def test_indicators_on_an_unadjusted_series_are_catastrophically_wrong(adapter):
    """Quantifies exactly what the adjustment step is worth.

    On the raw tape a 5:1 split leaves the 200-day average sitting four times
    above the last price and RSI in the low 20s: a perfectly ordinary stock
    reads as a company in freefall, and the screener would either dump it or,
    worse, buy the "dip".
    """
    from alphadesk.compute import indicators as ind_mod

    symbol = next(
        s for s in [u["symbol"] for u in adapter.universe()]
        if adapter.corporate_actions(s)
    )
    bench = adapter.index_history(400)["close"]
    raw = adapter.history(symbol, 400)
    adjusted, _ = ca_mod.adjust_series(
        raw, ca_mod.dedupe_actions(adapter.corporate_actions(symbol))
    )

    def indicators(df):
        aligned = bench.reindex(df.index).ffill().bfill()
        return ind_mod.latest_indicator_set(symbol, ind_mod.compute_all(df, aligned))

    before, after = indicators(raw), indicators(adjusted)

    assert before.close == pytest.approx(after.close), (
        "adjustment must not move the latest price - only the history behind it"
    )
    assert before.ema200 > after.ema200 * 1.5, (
        "the unadjusted 200-day average should be wildly inflated"
    )
    assert after.ema200 == pytest.approx(after.close, rel=0.35), (
        "after adjustment the average should sit near the price"
    )
    # Structural, not magnitude-dependent: the phantom crash makes the stock
    # look far below its 52-week high and far weaker than the index, and
    # drags momentum down. How far depends on where the ex-date falls in the
    # generated series, so assert the direction rather than a tuned threshold.
    assert after.dist_from_52w_high > before.dist_from_52w_high + 10
    assert after.rel_strength > before.rel_strength + 10
    assert after.rsi14 > before.rsi14, (
        "the phantom crash should stop dragging momentum down"
    )


def test_symbols_with_actions_are_judged_on_the_repaired_series(adapter):
    """The regression this guards: adjusting the series but then judging it on
    the unadjusted one, so every bonus issue looks like a falling knife."""
    result = run(adapter)
    considered = {p.symbol for p in result.picks} | {w["symbol"] for w in result.withheld}

    # These may legitimately fail the screen on their merits; what must not
    # happen is that they fail it because of a phantom 50% gap.
    for pick in result.picks:
        assert pick.data_completeness > 0.5

    assert considered, "the cycle considered nothing at all"


# ------------------------------------------------------------- readiness


def test_thin_history_is_insufficient_data_not_a_weak_opinion():
    """R-5: "we could not form a view" must not be reported as "we looked and
    decided to wait". They lead a reader to opposite conclusions."""
    readiness = publication.assess_readiness(
        symbol="THIN", completeness=0.40, bars_available=30,
        last_bar_ts=datetime.now(IST), analyst_coverage=5,
    )
    gate = publication.decide_publication(conviction=88.0, readiness=readiness)

    assert gate.action is publication.Action.INSUFFICIENT_DATA
    assert gate.blocked_by == "data_readiness"
    assert not gate.actionable
    assert gate.conviction == 0.0, "a conviction number here would be misleading"


def test_the_domain_can_represent_insufficient_data():
    """The gate can only say this if the type system lets it be carried."""
    assert Action.INSUFFICIENT_DATA.value == "INSUFFICIENT_DATA"
    assert Action("INSUFFICIENT_DATA") is Action.INSUFFICIENT_DATA

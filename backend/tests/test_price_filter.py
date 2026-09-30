"""filter.price: 'stocks under 500 rupees' (QUERY_ROUTING §5.1, H14 price slice).

The number is the user's, read by the deterministic parser, never by a model. What can break and
would matter: 'price to earnings under 20' becoming a price filter; 'top 10' becoming 'price <= 10';
'low price stocks' becoming an invented threshold; a company with no price passing the filter.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import query_reader as qr
from alphadesk.services import themes

UNIVERSE = get_adapter("mock", 502).universe()


def _constraints(text):
    return [c.describe() for c in themes.parse_query(text).constraints]


@pytest.mark.parametrize("text,expected", [
    ("stocks under 500 rupees", ["price ≤ 500"]),
    ("stocks under ₹500", ["price ≤ 500"]),
    ("shares below rs 100", ["price ≤ 100"]),
    ("stocks under Rs.250", ["price ≤ 250"]),
    ("stocks priced above 1000 rupees", ["price ≥ 1000"]),
])
def test_a_stated_price_is_read_with_its_direction(text, expected):
    assert _constraints(text) == expected


def test_price_to_earnings_is_not_a_price_filter():
    assert _constraints("pharma with price to earnings under 20") == ["pe ≤ 20"]


def test_a_count_is_not_a_price():
    """'top 10' must never become 'price <= 10'."""
    assert _constraints("top 10 stocks under 500 rupees") == ["price ≤ 500"]
    assert _constraints("top 10 rupee stocks") == []


def test_a_price_word_without_a_number_is_reported_not_turned_into_a_threshold():
    intent = themes.parse_query("low price stocks in rupees")
    assert intent.constraints == []
    assert any("needs a number" in i["why"] for i in intent.ignored)


def test_penny_stocks_are_still_not_a_filter():
    assert _constraints("penny stocks") == []


def test_the_reader_puts_the_price_in_the_plan():
    r = asyncio.run(qr.read_query("pharma stocks under 500 rupees", UNIVERSE, llm_factory=None,
                                  tag_vocabulary=[]))
    assert r.filters.sectors == ["Pharma"]
    assert [u.id for u in r.plan.concepts if u.id.startswith("constraint.")] == ["constraint.price"]
    assert r.plan.get("constraint.price")[0].params == {"operator": "<=", "value": 500.0}


def test_only_names_at_or_under_the_price_are_listed_and_an_unknown_price_is_not_a_match():
    universe = [{"symbol": s, "name": s, "sector": "IT"} for s in ("A", "B", "C", "D")]
    funds = {"A": {"price": 120.0}, "B": {"price": 500.0}, "C": {"price": 900.0}, "D": {"price": None}}
    res = themes.understand("IT stocks under 500 rupees", universe, funds)
    assert set(res.symbols) == {"A", "B"}
    assert [u["symbol"] for u in res.unchecked] == ["D"]


def test_the_filter_metrics_carry_the_last_close_as_the_price(monkeypatch):
    class Feed:
        MARKET_CAP_INR_PER_UNIT = 1.0
        name = "feed"

        def fundamentals(self, symbol):
            return {"pe": 20.0, "market_cap": 1e12}

        def history(self, symbol, days, as_of=None):
            return pd.DataFrame({"close": [100.0] * 150 + [123.45]})

    monkeypatch.setattr(app_module, "adapter", Feed())
    app_module.STATE["query_metrics"] = None
    app_module.STATE["query_metrics_inflight"] = None
    try:
        metrics = asyncio.run(app_module._query_metrics([{"symbol": "X", "name": "X", "sector": "IT"}]))
        assert metrics["X"]["price"] == pytest.approx(123.45)
    finally:
        app_module.STATE["query_metrics"] = None

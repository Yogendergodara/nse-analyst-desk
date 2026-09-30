"""The real-symbol list (`universe._CORE`) that the yfinance adapter covers (P-7).

What can break and would matter: a row added under a sector the product does not know, so it is
scored on nobody's sleeves and never matches a sector filter; the same symbol twice, so one row
silently shadows the other in `sector_of` / `name_of`; a synthetic fixture or padding symbol leaking
into the list of names that are asked of the real feed and shown as real companies.
"""

from __future__ import annotations

import re
from collections import Counter

from alphadesk.adapters.universe import _CORE, SECTORS, UNIVERSE


def test_every_real_symbol_is_filed_under_a_known_sector():
    """A new listing added under 'Internet' or a typo like 'Bank' would be absent from every sector
    query and scored on the default sleeves without anyone deciding that."""
    unknown = [(sym, sector) for sym, _name, sector in _CORE if sector not in SECTORS]
    assert unknown == [], f"_CORE rows under a sector not in SECTORS: {unknown}"


def test_no_symbol_is_listed_twice():
    """`_BY_SYMBOL` keeps the last row, so a duplicate quietly replaces the first one's sector."""
    dupes = [sym for sym, n in Counter(sym for sym, _n, _s in _CORE).items() if n > 1]
    assert dupes == []
    assert len({u["symbol"] for u in UNIVERSE}) == len(UNIVERSE)


def test_the_real_list_holds_only_real_looking_nse_symbols_with_names():
    """The mock pads with `NSE123` and the bad-books fixtures are `ZZ...`: neither may ever sit among
    the names the real adapter asks Yahoo for and shows as companies."""
    pattern = re.compile(r"^[A-Z0-9][A-Z0-9&-]*$")
    bad = [sym for sym, name, _s in _CORE
           if not pattern.match(sym) or re.match(r"^NSE\d+$", sym) or sym.startswith("ZZ")
           or not name.strip()]
    assert bad == []

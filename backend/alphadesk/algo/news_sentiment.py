"""Deterministic financial-news sentiment and materiality (lexicon, no LLM).

Real headlines carry no score attached — Yahoo returns the article, not a
number (`adapters/yfinance_nse.py`) — so every real-adapter headline reached
`services/portfolio.py`'s health scorer with `sentiment=None`, and that scorer
only averages items that carry *both* a sentiment and a materiality
(`n.get("sentiment") is not None and n.get("materiality") is not None`). The
entire real news channel was therefore silently discarded from the health
score and from the News & Sentiment analyst's evidence pack — not wrong, just
empty.

This module is a phrase lexicon, in the spirit of Loughran-McDonald
(`docs/ALGORITHMS.md` P2 #22): count which known financial phrases appear in
a headline and read off the sentiment and materiality attached to each. It is
deterministic arithmetic over words that are actually in the text, which is
what makes it a measurement rather than an invented number — the line
CLAUDE.md draws is between arithmetic and something a model made up, not
between "precise" and "crude" arithmetic.

Two honesty rules carried over from the rest of the codebase:

- **A headline that matches nothing stays unscored.** Defaulting an
  unrecognised headline to "neutral" (0.0, materiality 1) would be reporting a
  measurement that was never taken — exactly the `None` vs `0.0` distinction
  CLAUDE.md calls out. `score_headline` returns `(None, None)` in that case,
  and the caller already knows to skip it.
- **Materiality tracks the worst single driver, not the average.** A
  headline mentioning both a routine buyback and a regulatory probe is not a
  moderate story: it is the probe headline with a buyback mentioned in
  passing.

This is a materially weaker signal than FinBERT (`docs/ALGORITHMS.md` P2 #21,
still open) — a fixed phrase list has no context and no negation handling
("results were not as bad as feared" scores as negative). It replaces
"nothing" with "a crude but real measurement," not with "a good one."
"""

from __future__ import annotations

import re

# word/sentiment/materiality, longest phrase first so "profit growth" beats a
# bare "profit". Materiality follows the FR-303 1..5 scale: 5 = thesis-moving
# (fraud, insolvency, regulatory action), 1 = routine.
_PHRASES: dict[str, tuple[float, int]] = {
    # results & guidance
    "beats estimates": (0.6, 4), "beat estimates": (0.6, 4),
    "misses estimates": (-0.6, 4), "miss estimates": (-0.6, 4),
    "record profit": (0.7, 5), "record revenue": (0.6, 4),
    "profit surge": (0.6, 4), "profit soars": (0.6, 4),
    "profit growth": (0.4, 3), "profit jumps": (0.5, 4),
    "profit falls": (-0.5, 4), "profit declines": (-0.5, 4),
    "profit plunges": (-0.7, 5), "loss widens": (-0.6, 4),
    "swings to loss": (-0.6, 4), "posts loss": (-0.5, 4),
    "margin expansion": (0.4, 3), "margin pressure": (-0.4, 3),
    "guidance cut": (-0.6, 4), "raises guidance": (0.5, 4),
    "revenue growth": (0.3, 3), "revenue decline": (-0.4, 3),
    # ratings & analyst actions
    "rating upgrade": (0.5, 4), "upgrades to buy": (0.5, 4),
    "rating downgrade": (-0.5, 4), "downgrades to sell": (-0.5, 4),
    "target price raised": (0.4, 3), "target price cut": (-0.4, 3),
    "outperform": (0.4, 3), "underperform": (-0.4, 3),
    # orders, deals, expansion
    "wins order": (0.4, 4), "bags order": (0.4, 4), "wins contract": (0.4, 4),
    "capacity expansion": (0.3, 3), "capex plan": (0.2, 3),
    "new facility": (0.2, 2), "plant shutdown": (-0.4, 3),
    "merger": (0.1, 4), "acquisition": (0.2, 4), "acquires stake": (0.2, 3),
    "stake sale": (0.1, 3), "divests": (0.0, 3), "partnership": (0.2, 2),
    "buyback": (0.3, 3), "special dividend": (0.3, 3), "dividend": (0.15, 2),
    "stock split": (0.1, 2), "bonus issue": (0.1, 3),
    # distress & regulatory
    "fraud": (-0.9, 5), "accounting fraud": (-0.95, 5),
    "insolvency": (-0.9, 5), "bankruptcy": (-0.9, 5), "default": (-0.7, 5),
    "regulatory probe": (-0.6, 5), "under investigation": (-0.6, 5),
    "raid": (-0.6, 5), "penalty": (-0.4, 4), "fined": (-0.4, 4),
    "litigation": (-0.4, 4), "lawsuit": (-0.4, 4),
    "promoter pledge": (-0.3, 4), "pledge shares": (-0.3, 4),
    "resigns": (-0.3, 3), "steps down": (-0.2, 3), "layoffs": (-0.4, 4),
    "job cuts": (-0.4, 4), "strike": (-0.3, 3), "plunges": (-0.6, 4),
    "crashes": (-0.6, 4), "tumbles": (-0.5, 4), "surges": (0.5, 3),
    "rallies": (0.4, 3), "hits record high": (0.4, 3), "hits 52-week high": (0.4, 3),
    "hits 52-week low": (-0.4, 3),
}

_PHRASE_KEYS = sorted(_PHRASES, key=len, reverse=True)
_WORD_BOUNDARY = {p: re.compile(rf"\b{re.escape(p)}\b") for p in _PHRASE_KEYS}


def score_headline(text: str) -> tuple[float | None, int | None]:
    """Score one headline (or headline + summary) against the phrase lexicon.

    Returns `(sentiment, materiality)`, both `None` when nothing in the
    lexicon matched — an unmeasured headline, not a neutral one.
    """
    haystack = (text or "").lower()
    if not haystack.strip():
        return None, None

    hits = [_PHRASES[p] for p in _PHRASE_KEYS if _WORD_BOUNDARY[p].search(haystack)]
    if not hits:
        return None, None

    sentiment = sum(s for s, _ in hits) / len(hits)
    materiality = max(m for _, m in hits)
    return round(max(-1.0, min(1.0, sentiment)), 3), materiality


__all__ = ["score_headline"]

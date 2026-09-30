"""Typo-tolerant reading of the query's OWN vocabulary (QUERY_ROUTING §14.1 N1, H21).

The keyword fallback only matched exact words, so "mid tire", "pharama" and "chemcal" fell through
as words nobody understood. This corrects a word to a word the catalogue already knows.

What it is careful about, because a wrong "fix" is a filter the user never asked for:

* It corrects only words the parser does not already understand, and only INTO the fixed
  vocabulary: catalogue triggers, sector words, constraint words, size words. It never looks at
  company names, so a typo can never become a name filter (the CHOLAFIN class of failure).
* Plurals are recognised exactly ("banks" -> "bank"); they are not a fuzzy guess.
* A single word is corrected only when it is long enough (6+ letters) to make one edit
  meaningful, only to a single unique best match, and never from a small list of ordinary words
  that happen to sit one edit from a trigger ("valve"/"value").
* A short word is corrected only as part of a known phrase whose other word matches exactly
  ("mid tire" -> "mid tier"), because "tire" alone is a real word.
* Every correction is returned so the reading can show what it assumed.

Distance is restricted Damerau-Levenshtein (a swap of neighbours is one edit), implemented here so
no dependency is added for it.
"""

from __future__ import annotations

import re

MIN_SINGLE_LEN = 6            # a one-edit fix is only meaningful on a word this long
MIN_TARGET_LEN = 4
LONG_WORD = 10                # two edits are tolerated from here up
TOKEN = re.compile(r"[A-Za-z]+")

# Ordinary words that sit one or two edits from a trigger and mean something else. Extend with a
# word and a reason when a real false correction is found; never loosen the rules instead.
NOT_TYPOS = frozenset({
    "valve", "valves",            # value
    "qualify", "qualified",       # quality
    "tender", "tenders",          # tenders/render... never 'tender' -> anything
    "banker", "bankers",          # banks
    "cheer", "poser", "powder",   # cheap / power / poser
    "carpet", "metallic",         # car / metal
    "prices", "pricey",           # priced (a price filter only ever comes with a number)
})


def distance(a: str, b: str, limit: int | None = None) -> int:
    """Restricted Damerau-Levenshtein. With `limit`, returns limit+1 as soon as it is exceeded."""
    a, b = a.lower(), b.lower()
    if a == b:
        return 0
    if limit is not None and abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if limit is not None and min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _plural_of(token: str, words: set[str]) -> str | None:
    """`banks` -> `bank`, `industries` -> `industry`: exact plural forms of a known word."""
    t = token.lower()
    candidates = []
    if t.endswith("ies"):
        candidates.append(t[:-3] + "y")
    if t.endswith("es"):
        candidates.append(t[:-2])
    if t.endswith("s"):
        candidates.append(t[:-1])
    for c in candidates:
        if len(c) >= MIN_TARGET_LEN and c in words:
            return c
    return None


def _unique_best(token: str, words: set[str], limit: int) -> str | None:
    best: list[str] = []
    best_d = limit + 1
    for w in sorted(words):
        if len(w) < MIN_TARGET_LEN:
            continue
        d = distance(token, w, limit)
        if d < best_d:
            best, best_d = [w], d
        elif d == best_d and d <= limit:
            best.append(w)
    return best[0] if len(best) == 1 and best_d <= limit else None


def correct(text: str, words: set[str], phrases: set[str], known: set[str]) -> tuple[str, list[dict]]:
    """(corrected text, [{"from", "to", "why"}]).

    `words`   single words of the vocabulary; `phrases` its two-word phrases (lower case);
    `known`   words the parser already understands or deliberately ignores (never touched).
    """
    tokens = list(TOKEN.finditer(text))
    lowered = [m.group(0).lower() for m in tokens]
    corrections: list[dict] = []
    replace: dict[int, str] = {}

    two_word = [tuple(p.split()) for p in phrases if len(p.split()) == 2]

    for i, tok in enumerate(lowered):
        if len(tok) < MIN_TARGET_LEN or tok in words or tok in known or tok in NOT_TYPOS:
            continue

        # 1. an exact plural of a word we know
        base = _plural_of(tok, words)
        if base:
            replace[i] = base
            corrections.append({"from": tok, "to": base, "why": "plural"})
            continue

        # 2. a phrase whose other word is exact: "mid tire" -> "mid tier"
        fixed = None
        for w1, w2 in two_word:
            if i > 0 and lowered[i - 1] == w1 and distance(tok, w2, 1) == 1:
                fixed = w2
            elif i + 1 < len(lowered) and lowered[i + 1] == w2 and distance(tok, w1, 1) == 1:
                fixed = w1
            if fixed:
                break
        if fixed:
            replace[i] = fixed
            corrections.append({"from": tok, "to": fixed, "why": "a typo inside a known phrase"})
            continue

        # 3. a long word one edit (two, if very long) from exactly one known word
        if len(tok) >= MIN_SINGLE_LEN:
            limit = 2 if len(tok) >= LONG_WORD else 1
            target = _unique_best(tok, words, limit)
            if target:
                replace[i] = target
                corrections.append({"from": tok, "to": target, "why": "a typo"})

    if not replace:
        return text, []
    out, last = [], 0
    for i, m in enumerate(tokens):
        out.append(text[last:m.start()])
        out.append(replace.get(i, m.group(0)))
        last = m.end()
    out.append(text[last:])
    return "".join(out), corrections

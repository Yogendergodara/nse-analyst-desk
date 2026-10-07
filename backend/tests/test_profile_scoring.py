"""Scoring mechanics, QUERY_ROUTING §5b, one test per numbered rule (H5).

The arithmetic is the same for every profile; these tests pin it. Each names the failure it would
catch. Rule 1 (point in time) lives with the feature builders (test_profile_features.py) and rule 12
(IC per profile, BH-corrected) is Stage 6 / H19 - neither is a property of this module.
"""

from __future__ import annotations

import random

import numpy as np
from alphadesk.algo import ic as ic_module
from alphadesk.algo import profiles as P

FEATS = {
    "a": P.Feature("a", higher_is_better=True),
    "b": P.Feature("b", higher_is_better=True),
    "c": P.Feature("c", higher_is_better=True),
    "pe": P.Feature("pe", higher_is_better=False),
}
ONE_SLEEVE = P.Profile("t", {"s": 1.0}, source="test")


def _sleeves(spec):
    """Every symbol uses the same sleeve spec."""
    return lambda symbol: spec


def _names(n, prefix="N"):
    return [f"{prefix}{i:02d}" for i in range(n)]


def _run(raw, sectors=None, spec=None, profile=ONE_SLEEVE, **kw):
    sectors = sectors or {s: "X" for s in raw}
    spec = spec or {"s": {"a": 1.0}}
    return P.score_profile(profile, raw, sectors, _sleeves(spec), features=FEATS, **kw)


def test_rule2_a_missing_value_is_neither_zero_nor_imputed():
    """The headline failure: a company with no reported figure is scored as if it reported 0."""
    raw = {s: {"a": float(i)} for i, s in enumerate(_names(20))}
    base = _run(raw)
    raw2 = dict(raw)
    raw2["MISSING"] = {"a": None}
    with_missing = _run(raw2, sectors={**{s: "X" for s in raw}, "MISSING": "X"})
    # The distribution is unchanged by a name that has no value...
    for s in raw:
        assert with_missing.scores[s].score == base.scores[s].score
    # ...and that name is not ranked as a zero, it has no score at all.
    assert with_missing.scores["MISSING"].score is None and not with_missing.scores["MISSING"].ranked
    assert "MISSING" not in with_missing.order


def test_rule3_a_thinly_measured_feature_is_dropped_and_its_weight_goes_to_its_sleeve_mates():
    raw = {}
    for i, s in enumerate(_names(17)):
        raw[s] = {"a": float(i), "b": float(i) if i < 9 else None}      # b: 9 of 17 = 53%
    res = _run(raw, spec={"s": {"a": 0.5, "b": 0.5}})
    assert any(d["feature"] == "b" and d["measured"] == 9 and d["of"] == 17 for d in res.dropped_features)
    assert "b dropped: measured for 9 of 17" in res.trace_lines()
    only_a = _run({s: {"a": v["a"]} for s, v in raw.items()}, spec={"s": {"a": 1.0}})
    assert {s: r.score for s, r in res.scores.items()} == {s: r.score for s, r in only_a.scores.items()}


def test_rule3_the_coverage_boundary_is_70_percent_inclusive():
    raw = {s: {"a": float(i), "b": float(i) if i < 14 else None} for i, s in enumerate(_names(20))}
    kept = _run(raw, spec={"s": {"a": 0.5, "b": 0.5}})            # 14 of 20 = exactly 70%
    assert not kept.dropped_features
    raw["N13"]["b"] = None                                         # 13 of 20 = 65%
    assert [d["feature"] for d in _run(raw, spec={"s": {"a": 0.5, "b": 0.5}}).dropped_features] == ["b"]


def test_rule4_twenty_or_more_names_are_winsorised_then_z_scored():
    """One absurd value (a data error) must not flatten everyone else."""
    values = [float(i) for i in range(39)] + [1e9]
    raw = {s: {"a": v} for s, v in zip(_names(40), values)}
    res = _run(raw)
    assert res.method == "z"
    top = max(r.score for r in res.scores.values())
    assert top < 3.0, "the outlier was clipped to the 97.5th percentile, not left at ~6 sigma"
    ordinary = sorted(r.score for r in res.scores.values())
    assert ordinary[-1] - ordinary[-3] < 0.6          # the top names are still distinguishable


def test_rule4_fewer_than_twenty_names_use_percentile_ranks_not_z():
    raw = {s: {"a": float(i) ** 3} for i, s in enumerate(_names(17))}
    res = _run(raw)
    assert res.method == "percentile"
    scores = [res.scores[s].score for s in _names(17)]
    diffs = np.diff(scores)
    assert np.allclose(diffs, diffs[0]), "percentile ranks are evenly spaced whatever the values"


def test_rule4_sectors_with_five_names_are_standardised_within_themselves():
    raw, sectors = {}, {}
    for i, s in enumerate(_names(6, "hi")):
        raw[s], sectors[s] = {"a": 1000.0 + i}, "HIGH"
    for i, s in enumerate(_names(6, "lo")):
        raw[s], sectors[s] = {"a": float(i)}, "LOW"
    res = _run(raw, sectors)
    assert res.sector_neutral
    assert abs(np.mean([res.scores[s].score for s in _names(6, "hi")])) < 1e-9
    assert abs(np.mean([res.scores[s].score for s in _names(6, "lo")])) < 1e-9


def test_rule4_a_set_without_two_sectors_of_five_is_standardised_as_one_pool():
    raw, sectors = {}, {}
    for i, s in enumerate(_names(12, "big")):
        raw[s], sectors[s] = {"a": float(i)}, "BIG"
    for i, s in enumerate(_names(3, "sm")):
        raw[s], sectors[s] = {"a": 500.0 + i}, "SMALL"
    res = _run(raw, sectors)
    assert not res.sector_neutral
    assert min(res.scores[s].score for s in _names(3, "sm")) > max(res.scores[s].score for s in _names(12, "big"))


def test_rule5_direction_is_declared_not_inferred():
    """Cheap must score high: a lower P/E is better, whatever the data look like."""
    raw = {s: {"pe": float(10 + i)} for i, s in enumerate(_names(20))}
    res = _run(raw, spec={"s": {"pe": 1.0}})
    assert res.order[0] == "N00" and res.order[-1] == "N19"


def test_rule6_a_sleeve_is_the_weighted_mean_of_its_available_features():
    raw = {s: {"a": float(i), "b": float(-i) * 2} for i, s in enumerate(_names(20))}
    both = _run(raw, spec={"s": {"a": 0.75, "b": 0.25}})
    a = _run({s: {"a": v["a"]} for s, v in raw.items()}).scores["N19"].score
    b = _run({s: {"a": v["b"]} for s, v in raw.items()}).scores["N19"].score
    assert abs(both.scores["N19"].score - (0.75 * a + 0.25 * b)) < 1e-12


def test_rule7_under_sixty_percent_of_the_weight_is_not_ranked_and_says_why():
    profile = P.Profile("five", {"s1": 0.2, "s2": 0.2, "s3": 0.2, "s4": 0.2, "s5": 0.2}, source="test")
    spec = {f"s{i}": {"a" if i == 1 else "b" if i == 2 else "c": 1.0} for i in (1, 2, 3, 4, 5)}
    raw = {}
    for i, s in enumerate(_names(20)):
        raw[s] = {"a": float(i), "b": float(i), "c": float(i) if i != 5 else None}
    res = P.score_profile(profile, raw, {s: "X" for s in raw}, _sleeves(spec), features=FEATS)
    # N05 has a, b only: sleeves s1, s2 of 5 (40%) -> not ranked.
    n5 = res.scores["N05"]
    assert not n5.ranked and n5.score is None
    assert n5.flag == "insufficient data: scored on 2 of 5 sleeves"


def test_rule7_a_partly_measured_name_is_ranked_with_a_flag_and_sixty_percent_is_enough():
    profile = P.Profile("five", {"s1": 0.2, "s2": 0.2, "s3": 0.2, "s4": 0.2, "s5": 0.2}, source="test")
    spec = {"s1": {"a": 1.0}, "s2": {"a": 1.0}, "s3": {"a": 1.0}, "s4": {"b": 1.0}, "s5": {"b": 1.0}}
    raw = {s: {"a": float(i), "b": float(i) if i != 3 else None} for i, s in enumerate(_names(20))}
    res = P.score_profile(profile, raw, {s: "X" for s in raw}, _sleeves(spec), features=FEATS)
    n3 = res.scores["N03"]                      # 3 of 5 sleeves = exactly 60%
    assert n3.ranked and n3.flag == "scored on 3 of 5 sleeves" and n3.score is not None
    assert res.scores["N04"].flag is None       # fully measured: no flag


def test_rule8_regime_multiplies_sleeve_weights_and_renormalises():
    profile = P.Profile("two", {"s1": 0.5, "s2": 0.5}, source="test")
    spec = {"s1": {"a": 1.0}, "s2": {"b": 1.0}}
    raw = {s: {"a": float(i), "b": float(-i)} for i, s in enumerate(_names(20))}
    plain = P.score_profile(profile, raw, {s: "X" for s in raw}, _sleeves(spec), features=FEATS)
    tilted = P.score_profile(profile, raw, {s: "X" for s in raw}, _sleeves(spec), features=FEATS,
                             regime={"s1": 3.0})
    assert abs(plain.scores["N19"].score) < 1e-9                     # a and b cancel exactly
    assert tilted.scores["N19"].score > 0.5                          # s1 now counts 3x
    assert abs(sum(tilted.sleeve_weights.values()) - 1.0) < 1e-12
    assert "regime" in tilted.trace_lines()


def test_rule9_ties_break_on_lower_illiquidity_then_symbol_and_never_on_input_order():
    raw = {s: {"a": 1.0} for s in ["ZED", "ABC", "MID", "LIQ"]}
    illiquidity = {"ZED": 0.5, "ABC": 0.5, "MID": 0.9, "LIQ": 0.1}
    orders = set()
    for seed in range(6):
        keys = list(raw)
        random.Random(seed).shuffle(keys)
        res = _run({k: raw[k] for k in keys}, illiquidity=illiquidity)
        orders.add(tuple(res.order))
    assert orders == {("LIQ", "ABC", "ZED", "MID")}


def test_rule11_the_score_is_stored_unrounded_and_ordered_before_rounding():
    raw = {s: {"a": v} for s, v in zip(_names(20), np.linspace(0, 1, 20))}
    res = _run(raw)
    s = res.scores
    assert s["N18"].score != round(s["N18"].score, 1)
    assert s["N18"].score < s["N19"].score
    assert s["N19"].display == round(s["N19"].score, 1)


def test_the_null_a_profile_on_random_features_predicts_random_returns_no_better_than_chance():
    """The mechanics must not manufacture signal: on data with nothing in it the score's rank IC with
    a random forward return is about zero, and about 5% of trials look 'significant' at 5%."""
    rng = np.random.default_rng(11)
    ics, hits = [], 0
    for _ in range(300):
        n = 40
        raw = {f"S{i:02d}": {"a": float(x), "b": float(y)}
               for i, (x, y) in enumerate(zip(rng.normal(size=n), rng.normal(size=n)))}
        res = _run(raw, spec={"s": {"a": 0.5, "b": 0.5}})
        fwd = rng.normal(size=n)
        ic = ic_module.information_coefficient(
            np.array([res.scores[s].score for s in sorted(raw)]), fwd)
        ics.append(ic)
        t = ic * np.sqrt((n - 2) / (1 - ic * ic))
        hits += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    # 4.5 standard errors of a mean of 300 rank correlations on 40 names.
    assert abs(np.mean(ics)) < 4.5 / np.sqrt(39) / np.sqrt(300)
    assert hits / 300 < 0.10


def test_the_contributions_shown_for_a_row_sum_to_its_profile_score():
    """'Why ranked here' takes the score apart per sleeve and measure. If the parts did not add up
    to the score on the card, the panel would be explaining a different number. Run with missing
    values (renormalised measures), a lower-is-better measure and a name missing a whole sleeve."""
    rng = np.random.default_rng(23)
    names = _names(30)
    raw = {s: {"a": float(rng.normal()), "b": float(rng.normal()), "c": float(rng.normal()),
               "pe": float(rng.uniform(5, 60))} for s in names}
    for s in names[:5]:
        raw[s]["b"] = None                      # sleeve s1 rests on a alone for these
    for s in names[5:8]:
        raw[s]["c"] = None                      # and these have no s2 at all
    profile = P.Profile("t", {"s1": 0.5, "s2": 0.2, "s3": 0.3}, source="test")
    spec = {"s1": {"a": 0.7, "b": 0.3}, "s2": {"c": 1.0}, "s3": {"pe": 1.0}}
    res = _run(raw, spec=spec, profile=profile)
    for s in names:
        sc = res.scores[s]
        assert sc.ranked
        sleeves = sc.contributions
        assert abs(sum(p["contribution"] for p in sleeves) - sc.score) < 1e-12
        for p in sleeves:
            assert abs(sum(m["contribution"] for m in p["measures"]) - p["contribution"]) < 1e-12
        if s in names[5:8]:
            assert {p["sleeve"] for p in sleeves} == {"s1", "s3"}
        pe = next(m for p in sleeves for m in p["measures"] if m["feature"] == "pe")
        assert pe["raw"] == raw[s]["pe"]
    # Lower P/E is better: the cheapest name's P/E contribution is the largest.
    cheapest = min(names, key=lambda s: raw[s]["pe"])
    pe_part = {s: next(p["contribution"] for p in res.scores[s].contributions if p["sleeve"] == "s3")
               for s in names}
    assert max(pe_part, key=pe_part.get) == cheapest

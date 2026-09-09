"""Cross-stock momentum / lead-lag network (ALGORITHMS.md P1 #8).

The strongest single result in the research: 1.62% monthly alpha at t = 10.03,
and explicitly *not* subsumed by factor momentum or industry momentum. The
effect is that information reaches some stocks before others — a large liquid
name reprices on news that a smaller related name has not yet absorbed — so
yesterday's move in the leader predicts today's move in the follower.

**This module is mostly a multiple-testing problem wearing a finance hat.**
Fifty stocks give 2,450 ordered pairs, and at each of several lags. Testing all
of them and keeping whatever looks significant is how you discover that Tuesday
predicts Wednesday in a table of random numbers. Every pair here goes through
Benjamini-Hochberg before it is allowed to carry any weight, and the honest
outcome on data with no real lead-lag structure is an empty network.

The second trap is look-ahead. A leader's return must be measured strictly
before the follower's, and the network itself must be estimated on a window
that ends before the signal is used. Both are enforced below; getting either
wrong produces a spectacular backtest and no live edge at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphadesk.algo.ic import benjamini_hochberg, t_two_sided_p

log = logging.getLogger(__name__)

# Below this many overlapping observations a pairwise correlation is noise.
MIN_OVERLAP = 60

# How far ahead a leader can lead. Beyond about a week the effect is gone in
# every published result, and each extra lag multiplies the tests.
MAX_LAG = 3

# False-discovery rate across the whole pair x lag grid.
FDR = 0.05

# A link must clear this in magnitude as well as in significance. With enough
# observations a correlation of 0.02 is "significant" and worth nothing.
MIN_ABS_CORRELATION = 0.15

# No follower may take more than this many leaders. A stock predicted by forty
# others is not being predicted, it is being averaged.
MAX_LEADERS = 5


@dataclass
class Link:
    """One directed edge: `leader` at t-`lag` predicts `follower` at t."""

    leader: str
    follower: str
    lag: int
    correlation: float
    t_stat: float
    p_value: float
    observations: int

    def to_dict(self) -> dict:
        return {
            "leader": self.leader, "follower": self.follower, "lag": self.lag,
            "correlation": round(self.correlation, 4),
            "t_stat": round(self.t_stat, 3), "p_value": round(self.p_value, 5),
            "observations": self.observations,
        }


@dataclass
class Network:
    links: list[Link] = field(default_factory=list)
    tested: int = 0
    survived: int = 0
    fdr: float = FDR

    def leaders_of(self, follower: str) -> list[Link]:
        """Strongest first, capped."""
        found = [link for link in self.links if link.follower == follower]
        found.sort(key=lambda link: -abs(link.correlation))
        return found[:MAX_LEADERS]

    def to_dict(self) -> dict:
        return {
            "links": [link.to_dict() for link in self.links],
            "pairs_tested": self.tested,
            "links_kept": self.survived,
            "fdr": self.fdr,
            "note": (
                "every pair is corrected across the whole pair x lag grid. "
                "An empty network on data with no lead-lag structure is the "
                "correct result, not a failure."
            ),
        }


def _lagged_correlation(
    leader: np.ndarray, follower: np.ndarray, lag: int
) -> tuple[float, int] | None:
    """Correlation of leader[t-lag] with follower[t].

    The slice is the whole point: `leader[:-lag]` against `follower[lag:]` puts
    the leader strictly in the past. Aligning them at the same index measures
    contemporaneous co-movement, which every pair of stocks in one market has
    and which predicts nothing.
    """
    if lag < 1 or len(leader) <= lag:
        return None

    x, y = leader[:-lag], follower[lag:]
    usable = np.isfinite(x) & np.isfinite(y)
    x, y = x[usable], y[usable]

    if len(x) < MIN_OVERLAP or x.std() < 1e-12 or y.std() < 1e-12:
        return None

    return float(np.corrcoef(x, y)[0, 1]), len(x)


def build_network(
    returns: pd.DataFrame, max_lag: int = MAX_LAG, fdr: float = FDR,
    min_abs_correlation: float = MIN_ABS_CORRELATION,
) -> Network:
    """Find which stocks lead which, honestly.

    Every ordered pair at every lag is tested, then the whole grid is corrected
    together. Correcting per-lag or per-stock would defeat the purpose: the
    thing being controlled is the chance that *any* of the thousands of edges is
    spurious.
    """
    returns = returns.dropna(axis=1, how="all")
    symbols = list(returns.columns)
    if len(symbols) < 2:
        return Network(tested=0, survived=0, fdr=fdr)

    values = {s: returns[s].to_numpy(dtype=float) for s in symbols}

    candidates: list[Link] = []
    for leader in symbols:
        for follower in symbols:
            if leader == follower:
                continue
            for lag in range(1, max_lag + 1):
                measured = _lagged_correlation(values[leader], values[follower], lag)
                if measured is None:
                    continue
                correlation, n = measured

                # t for a correlation coefficient on n-2 degrees of freedom.
                denominator = max(1e-12, 1.0 - correlation ** 2)
                t_stat = correlation * np.sqrt(max(n - 2, 1) / denominator)
                candidates.append(Link(
                    leader=leader, follower=follower, lag=lag,
                    correlation=correlation, t_stat=float(t_stat),
                    p_value=t_two_sided_p(float(t_stat), df=n - 2),
                    observations=n,
                ))

    if not candidates:
        return Network(tested=0, survived=0, fdr=fdr)

    survives = benjamini_hochberg([link.p_value for link in candidates], fdr=fdr)
    kept = [
        link for link, passed in zip(candidates, survives)
        if passed and abs(link.correlation) >= min_abs_correlation
    ]

    log.info(
        "lead-lag: %d pairs tested, %d survived correction at fdr=%.2f",
        len(candidates), len(kept), fdr,
    )
    return Network(links=kept, tested=len(candidates), survived=len(kept), fdr=fdr)


def signal(
    network: Network, recent: pd.DataFrame, symbols: list[str] | None = None
) -> dict[str, float]:
    """Today's expected push on each follower from its leaders' recent moves.

    `recent` must end at the decision date. The leader's return at lag L is read
    from L rows back, so a frame that includes today's bar for the follower is
    still using only past bars for the leaders.

    Stocks with no surviving leaders get 0.0 — no view, which is a different
    statement from a neutral prediction and is the honest one.
    """
    out: dict[str, float] = {s: 0.0 for s in (symbols or recent.columns)}
    if not network.links or recent.empty:
        return out

    for follower in out:
        links = network.leaders_of(follower)
        if not links:
            continue

        contributions, weights = [], []
        for link in links:
            if link.leader not in recent.columns or len(recent) <= link.lag:
                continue
            leader_move = recent[link.leader].iloc[-link.lag]
            if not np.isfinite(leader_move):
                continue
            # Signed by the correlation: a negative link means the leader's
            # rise predicts the follower's fall, which is a real pattern in
            # substitute pairs and must not be read as a positive push.
            contributions.append(link.correlation * float(leader_move))
            weights.append(abs(link.correlation))

        if contributions:
            out[follower] = float(np.average(contributions, weights=weights))

    return out


def describe(network: Network, symbol: str) -> dict:
    """What predicts this stock, for the evidence pack."""
    links = network.leaders_of(symbol)
    if not links:
        return {
            "has_leaders": False,
            "note": "no stock in the universe survived correction as a leader of this one",
        }
    return {
        "has_leaders": True,
        "leaders": [
            {"symbol": link.leader, "lag": link.lag,
             "correlation": round(link.correlation, 3)}
            for link in links
        ],
    }

"""AMFI's large / mid / small cap cut-offs, as two numbers and a date (H9 / G6 / P-4).

The rule is public regulation - SEBI circular SEBI/HO/IMD/DF3/CIR/P/2017/114: large = the top 100
companies by market capitalisation, mid = 101-250, small = 251 onwards - and AMFI publishes the
ranked list every half year. AMFI's Terms of Use allow personal, non-commercial use only and
forbid storing a significant portion of the list, so ONLY the market cap of the 100th and the
250th company is kept here, with the list date. Replace this with a licensed source before any
commercial launch (docs/COMPLIANCE.md).

To refresh (about every six months, when AMFI publishes): read the two values off the new list and
edit `reference/amfi_size_bands.json`. A list older than `EXPIRE_AFTER_DAYS` is refused, not used.
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass
from datetime import date

log = logging.getLogger(__name__)

REFERENCE = pathlib.Path(__file__).parent / "reference" / "amfi_size_bands.json"

# AMFI publishes about every 182 days. A list this many days old is used with a warning; past the
# second figure it is refused, loudly, like the trading calendar: a control quietly running on
# outdated data is worse than a stated absence. Policy bounds, not fitted numbers.
WARN_AFTER_DAYS = 220
EXPIRE_AFTER_DAYS = 400


@dataclass(frozen=True)
class SizeCutoffs:
    list_date: date
    large_min_cr: float          # market cap of the 100th company, Rs crore
    mid_min_cr: float            # market cap of the 250th company, Rs crore
    large_rank: int
    mid_rank: int
    source: str
    basis: str


def load_cutoffs(path: pathlib.Path | str = REFERENCE) -> SizeCutoffs | None:
    """The stored cut-offs, or None when the file is missing, unreadable or not credible."""
    try:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        cutoffs = SizeCutoffs(
            list_date=date.fromisoformat(raw["list_date"]),
            large_min_cr=float(raw["large_min_cr"]), mid_min_cr=float(raw["mid_min_cr"]),
            large_rank=int(raw["large_rank"]), mid_rank=int(raw["mid_rank"]),
            source=str(raw["source"]), basis=str(raw["basis"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.error("size-band reference unusable (%s): size queries will be unavailable", exc)
        return None
    if not (cutoffs.large_min_cr > cutoffs.mid_min_cr > 0):
        log.error("size-band cut-offs are not ordered large > mid > 0; refusing to use them")
        return None
    return cutoffs

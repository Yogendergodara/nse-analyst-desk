"""Replay a stored decision (GAPS AG-6)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter

from alphadesk.api.deps import ApiError, CurrentUser
from alphadesk.services import replay

router = APIRouter(prefix="/api/decisions", tags=["decisions"])


@router.get("/{symbol}/replay")
async def replay_decision(symbol: str, user: CurrentUser, run_id: str | None = None) -> dict:
    """Can the latest (or a named run's) analyst decisions for `symbol` be reproduced?"""
    from alphadesk.api.app import STATE

    if run_id is not None:
        try:
            uuid.UUID(run_id)
        except ValueError:
            raise ApiError(400, "bad_run_id", "run_id must be a UUID") from None

    out = await replay.replay_symbol(STATE["store"], symbol.upper(), run_id)
    if not out["found"]:
        raise ApiError(404, "no_decision", f"no stored decision for {symbol.upper()}")
    return out

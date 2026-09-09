"""Notification preference, channel and rule endpoints (GAPS N-5 … N-8, F-3, F-4)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field

from alphadesk.api.deps import ApiError, CurrentUser, requires
from alphadesk.notify.preferences import Channel, DigestSlot, RuleType

router = APIRouter(prefix="/api/notifications", tags=["notifications"])


def _state() -> dict:
    from alphadesk.api.app import STATE

    return STATE


# --------------------------------------------------------------------- models


class ChannelIn(BaseModel):
    channel: Channel
    identifier: str = Field(min_length=1, max_length=400)
    push_keys: dict | None = None


class VerifyIn(BaseModel):
    token: str


class TriggerPrefIn(BaseModel):
    trigger: str
    enabled: bool | None = None
    min_severity: str | None = None
    channels: list[Channel] | None = None


class QuietHoursIn(BaseModel):
    timezone: str | None = None
    quiet_start: str | None = None      # "22:00"
    quiet_end: str | None = None
    max_per_hour: int | None = Field(default=None, ge=1, le=200)
    digests: list[DigestSlot] | None = None


class RuleIn(BaseModel):
    symbol: str
    rule_type: RuleType
    params: dict


class PushSubscriptionIn(BaseModel):
    endpoint: str
    keys: dict


# ------------------------------------------------------------------ channels


@router.get("/channels")
async def list_channels(user: CurrentUser) -> dict:
    identities = _state()["identities"]
    return {
        "channels": [
            {
                "id": i.id, "channel": i.channel.value, "identifier": i.identifier,
                "status": i.status, "usable": i.usable, "bounces": i.bounces,
            }
            for i in identities.for_user(user.id, usable_only=False)
        ]
    }


@router.post("/channels", status_code=status.HTTP_201_CREATED)
async def add_channel(body: ChannelIn, user: CurrentUser) -> dict:
    """N-6: an address is unusable until its owner confirms it."""
    identity = _state()["identities"].add(
        user.id, body.channel, body.identifier, body.push_keys
    )
    return {
        "id": identity.id,
        "status": identity.status,
        "verification_token": identity.verification_token,
        "note": "in production this token is sent to the address, never returned",
    }


@router.post("/channels/verify")
async def verify_channel(body: VerifyIn, user: CurrentUser) -> dict:
    try:
        identity = _state()["identities"].verify(body.token)
    except ValueError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "verification_failed", str(exc)) from None

    if identity.user_id != user.id:
        raise ApiError(status.HTTP_403_FORBIDDEN, "forbidden",
                       "that token belongs to another account")
    return {"id": identity.id, "status": identity.status}


@router.delete("/channels/{identity_id}")
async def revoke_channel(identity_id: str, user: CurrentUser) -> dict:
    identities = _state()["identities"]
    identity = identities.identities.get(identity_id)
    if identity is None or identity.user_id != user.id:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", "channel not found")
    identities.revoke(identity_id)
    return {"revoked": identity_id}


# ---------------------------------------------------------------- preferences


@router.get("/prefs")
async def get_prefs(user: CurrentUser) -> dict:
    prefs = _state()["preferences"]
    identities = _state()["identities"]
    return {
        **prefs.snapshot(user.id),
        "available_channels": sorted(c.value for c in identities.channels_for(user.id)),
        "digest_times": {"pre_open": "08:45", "mid_session": "12:30", "post_close": "16:15"},
    }


@router.put("/prefs/triggers")
async def set_trigger_pref(body: TriggerPrefIn, user: CurrentUser) -> dict:
    updates: dict[str, Any] = {}
    if body.enabled is not None:
        updates["enabled"] = body.enabled
    if body.min_severity is not None:
        updates["min_severity"] = body.min_severity
    if body.channels is not None:
        updates["channels"] = [c.value for c in body.channels]

    _state()["preferences"].set_trigger(user.id, body.trigger, **updates)
    return _state()["preferences"].snapshot(user.id)


@router.put("/prefs/quiet-hours")
async def set_quiet_hours(body: QuietHoursIn, user: CurrentUser) -> dict:
    from datetime import time as _time

    prefs = _state()["preferences"].get(user.id)

    def _parse(value: str | None):
        if value is None:
            return None
        try:
            hour, minute = value.split(":")
            return _time(int(hour), int(minute))
        except (ValueError, AttributeError):
            raise ApiError(status.HTTP_400_BAD_REQUEST, "bad_time",
                           f"expected HH:MM, got {value!r}") from None

    if body.timezone is not None:
        prefs.timezone = body.timezone
    if body.quiet_start is not None:
        prefs.quiet_start = _parse(body.quiet_start)
    if body.quiet_end is not None:
        prefs.quiet_end = _parse(body.quiet_end)
    if body.max_per_hour is not None:
        prefs.max_per_hour = body.max_per_hour
    if body.digests is not None:
        prefs.digests = set(body.digests)

    # This route mutates the preference object directly, so nothing had written
    # it back: quiet hours, timezone and digest slots were accepted, applied in
    # memory, and silently reverted on the next restart. Only `set_trigger`
    # persisted, which made the bug look intermittent.
    _state()["preferences"]._persist(user.id)

    return _state()["preferences"].snapshot(user.id)


# ---------------------------------------------------------------- custom rules


@router.get("/rules")
async def list_rules(user: CurrentUser) -> dict:
    return {
        "rules": [
            {
                "id": r.id, "symbol": r.symbol, "rule_type": r.rule_type.value,
                "params": r.params, "active": r.active,
                "last_fired_at": r.last_fired_at.isoformat() if r.last_fired_at else None,
            }
            for r in _state()["rules"].for_user(user.id)
        ]
    }


@router.post("/rules", status_code=status.HTTP_201_CREATED)
async def add_rule(
    body: RuleIn, user: Annotated[Any, Depends(requires("notifications:write"))]
) -> dict:
    rule = _state()["rules"].add(user.id, body.symbol, body.rule_type, body.params)
    return {"id": rule.id, "symbol": rule.symbol, "rule_type": rule.rule_type.value}


@router.delete("/rules/{rule_id}")
async def delete_rule(rule_id: str, user: CurrentUser) -> dict:
    store = _state()["rules"]
    rule = store.rules.get(rule_id)
    if rule is None or rule.user_id != user.id:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", "rule not found")
    store.remove(rule_id)
    return {"deleted": rule_id}


# ------------------------------------------------------------------ web push


@router.get("/push/key")
async def push_public_key(user: CurrentUser) -> dict:
    push = _state().get("web_push")
    if push is None:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, "push_unavailable",
                       "web push is not configured on this deployment")
    return {"public_key": push.vapid_public}


@router.post("/push/subscribe")
async def push_subscribe(body: PushSubscriptionIn, user: CurrentUser) -> dict:
    push = _state().get("web_push")
    if push is None:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, "push_unavailable",
                       "web push is not configured on this deployment")
    await push.subscribe(user.id, {"endpoint": body.endpoint, "keys": body.keys})
    return {"subscribed": True}


@router.delete("/push/subscribe")
async def push_unsubscribe(user: CurrentUser) -> dict:
    push = _state().get("web_push")
    if push is not None:
        await push.unsubscribe(user.id)
    return {"unsubscribed": True}


# ------------------------------------------------------------------ escalations


@router.get("/escalations")
async def escalations(user: CurrentUser) -> dict:
    """N-12: CRITICAL alerts that reached nobody."""
    log_ = _state()["escalations"]
    return {
        "outstanding": [
            {
                "notification_id": r.notification_id, "severity": r.severity,
                "attempted": r.attempted, "at": r.at.isoformat(),
            }
            for r in log_.outstanding
        ]
    }


@router.post("/escalations/{notification_id}/ack")
async def acknowledge(notification_id: str, user: CurrentUser) -> dict:
    return {"acknowledged": _state()["escalations"].acknowledge(notification_id)}

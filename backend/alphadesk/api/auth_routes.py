"""Account lifecycle endpoints (GAPS A-4, A-5, A-6, A-9).

Registration, verification, login, refresh, logout, password reset, profile,
export and deletion. Every response goes through the same error envelope, and
nothing here confirms whether an email address exists.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, status
from pydantic import BaseModel, EmailStr, Field

from alphadesk.api.deps import (
    AdminUser, ApiError, CurrentUser, get_auth_service,
)
from alphadesk.security.auth import AuthError, Role, TokenReused

router = APIRouter(prefix="/api/auth", tags=["auth"])


# --------------------------------------------------------------------- models


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=200)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class RefreshIn(BaseModel):
    refresh_token: str


class ResetRequestIn(BaseModel):
    email: EmailStr


class ResetIn(BaseModel):
    token: str
    new_password: str = Field(min_length=12, max_length=200)


class ProfileIn(BaseModel):
    capital: float | None = Field(default=None, gt=0)
    risk_profile: str | None = None
    timezone: str | None = None


class RoleIn(BaseModel):
    role: Role


# --------------------------------------------------------------------- routes


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterIn) -> dict:
    service = get_auth_service()
    try:
        # Hashing is ~240k PBKDF2 rounds - genuine CPU work, not I/O. Run off
        # the event loop thread or it freezes every other request and every
        # open WebSocket for the duration, same as a slow network call would.
        user = await asyncio.to_thread(service.register, str(body.email), body.password)
    except AuthError as exc:
        # Deliberately identical whether the address is taken or the password
        # is weak: a distinguishable response is an account-enumeration oracle.
        raise ApiError(status.HTTP_400_BAD_REQUEST, "registration_failed", str(exc)) from None

    return {
        "user": user.public(),
        "verification_token": service.issue_verification(user.id),
        "note": "in production this token is emailed, never returned",
    }


@router.post("/verify")
async def verify(token: str) -> dict:
    try:
        return {"user": get_auth_service().verify_email(token).public()}
    except AuthError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "verification_failed", str(exc)) from None


@router.post("/login")
async def login(body: LoginIn) -> dict:
    service = get_auth_service()
    try:
        # The headline bug: `authenticate` always runs a ~240k-round PBKDF2
        # hash (even on an unknown email, to keep timing uniform), which is
        # 100-300ms of pure CPU on the event loop thread. Two logins arriving
        # together used to serialise - the second waited out the first's hash
        # before its own request was even parsed, and every other user's
        # request/WebSocket stalled too. Off-thread, it runs in parallel.
        user = await asyncio.to_thread(service.authenticate, str(body.email), body.password)
    except AuthError as exc:
        raise ApiError(status.HTTP_401_UNAUTHORIZED, "invalid_credentials", str(exc)) from None
    return {**service.issue_tokens(user), "user": user.public()}


@router.post("/refresh")
async def refresh(body: RefreshIn) -> dict:
    service = get_auth_service()
    try:
        return service.refresh(body.refresh_token)
    except TokenReused as exc:
        raise ApiError(
            status.HTTP_401_UNAUTHORIZED, "token_reuse_detected", str(exc),
            {"action": "all sessions revoked - sign in again"},
        ) from None
    except AuthError as exc:
        raise ApiError(status.HTTP_401_UNAUTHORIZED, "refresh_failed", str(exc)) from None


@router.post("/logout")
async def logout(body: RefreshIn) -> dict:
    get_auth_service().logout(body.refresh_token)
    return {"ok": True}


@router.post("/password/reset-request")
async def reset_request(body: ResetRequestIn) -> dict:
    token = get_auth_service().request_reset(str(body.email))
    # Always the same answer, whether or not the account exists.
    return {
        "ok": True,
        "message": "if that address has an account, a reset link has been sent",
        "reset_token": token,
        "note": "the token is returned only outside production",
    }


@router.post("/password/reset")
async def reset(body: ResetIn) -> dict:
    try:
        user = await asyncio.to_thread(
            get_auth_service().reset_password, body.token, body.new_password
        )
        return {"user": user.public()}
    except AuthError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "reset_failed", str(exc)) from None


@router.get("/me")
async def me(user: CurrentUser) -> dict:
    return {"user": user.public(), "permissions": sorted(
        __import__("alphadesk.security.auth", fromlist=["PERMISSIONS"]).PERMISSIONS[user.role]
    )}


@router.patch("/me")
async def update_profile(body: ProfileIn, user: CurrentUser) -> dict:
    if body.capital is not None:
        user.capital = body.capital
    if body.risk_profile is not None:
        user.risk_profile = body.risk_profile
    if body.timezone is not None:
        user.timezone = body.timezone
    get_auth_service()._log("profile_updated", user.id)
    return {"user": user.public()}


@router.get("/me/export")
async def export_me(user: CurrentUser) -> dict:
    """A-5: the user's own data, on request."""
    return get_auth_service().export_account(user.id)


@router.delete("/me")
async def delete_me(user: CurrentUser) -> dict:
    return get_auth_service().delete_account(user.id)


# ----------------------------------------------------------------- admin only


@router.get("/users")
async def list_users(admin: AdminUser) -> dict:
    service = get_auth_service()
    return {"users": [u.public() for u in service.users.values() if u.active]}


@router.patch("/users/{user_id}/role")
async def set_role(user_id: str, body: RoleIn, admin: AdminUser) -> dict:
    service = get_auth_service()
    target = service.users.get(user_id)
    if target is None:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", "user not found")
    if target.id == admin.id and body.role is not Role.ADMIN:
        raise ApiError(
            status.HTTP_400_BAD_REQUEST, "self_demotion",
            "an administrator cannot remove their own admin role",
        )
    previous = target.role
    target.role = body.role
    service._log("role_changed", target.id, by=admin.id,
                 previous=previous.value, new=body.role.value)
    return {"user": target.public()}


@router.get("/audit")
async def audit_log(admin: AdminUser, limit: int = 200) -> dict:
    return {"entries": get_auth_service().audit[-limit:]}

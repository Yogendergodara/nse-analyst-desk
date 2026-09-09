"""Auth dependencies and the API contract (GAPS A-1 … A-3, §11).

Two things live here:

  * FastAPI dependencies that turn a bearer token into a `User`, so per-user
    isolation is enforced by the framework rather than by remembering to check
  * a single error envelope, so every failure looks the same to a client

`current_user` is deliberately strict and `optional_user` is the explicit
opt-out: a route that wants to be public has to say so.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from alphadesk.security.auth import AuthError, AuthService, Role, TokenExpired, User


# --------------------------------------------------------------------- errors


class ErrorBody(BaseModel):
    """One shape for every failure (§11)."""

    code: str
    message: str
    detail: dict | None = None
    correlation_id: str | None = None


def error_response(
    status_code: int, code: str, message: str, detail: dict | None = None,
    correlation_id: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": ErrorBody(
                code=code, message=message, detail=detail,
                correlation_id=correlation_id,
            ).model_dump()
        },
        headers={"X-Correlation-Id": correlation_id or ""},
    )


class ApiError(HTTPException):
    def __init__(self, status_code: int, code: str, message: str,
                 detail: dict | None = None) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.code = code
        self.message = message
        self.extra = detail


def unauthorised(message: str = "authentication required") -> ApiError:
    return ApiError(status.HTTP_401_UNAUTHORIZED, "unauthenticated", message)


def forbidden(message: str = "insufficient permissions") -> ApiError:
    return ApiError(status.HTTP_403_FORBIDDEN, "forbidden", message)


# --------------------------------------------------------------- dependencies

_auth: AuthService | None = None


def set_auth_service(service: AuthService) -> None:
    global _auth
    _auth = service


def get_auth_service() -> AuthService:
    if _auth is None:
        raise RuntimeError("auth service not initialised")
    return _auth


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise unauthorised("missing bearer token")
    return authorization.split(" ", 1)[1].strip()


async def current_user(
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    service = get_auth_service()
    try:
        return service.current_user(_bearer(authorization))
    except TokenExpired:
        raise ApiError(status.HTTP_401_UNAUTHORIZED, "token_expired",
                       "access token expired - refresh it") from None
    except AuthError as exc:
        raise unauthorised(str(exc)) from None


async def optional_user(
    authorization: Annotated[str | None, Header()] = None,
) -> User | None:
    """For routes that are deliberately public. The opt-out must be explicit."""
    if not authorization:
        return None
    try:
        return await current_user(authorization)
    except HTTPException:
        return None


def requires(permission: str):
    """Route guard: `Depends(requires("portfolio:write"))`."""

    async def _guard(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.has(permission):
            raise forbidden(f"role '{user.role.value}' lacks '{permission}'")
        return user

    return _guard


async def admin_user(user: Annotated[User, Depends(current_user)]) -> User:
    if user.role is not Role.ADMIN:
        raise forbidden("administrator role required")
    return user


# ------------------------------------------------------------- request context


def correlation_id(request: Request) -> str:
    """One id threaded through logs, metrics and the error envelope (§11)."""
    existing = request.headers.get("X-Correlation-Id")
    return existing or uuid.uuid4().hex[:12]


CurrentUser = Annotated[User, Depends(current_user)]
OptionalUser = Annotated[User | None, Depends(optional_user)]
AdminUser = Annotated[User, Depends(admin_user)]

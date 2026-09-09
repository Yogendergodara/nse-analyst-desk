"""Authentication, RBAC and per-user isolation (GAPS §6, A-1 … A-9, §4.2).

`grep -rn "jwt|authenticate"` previously returned nothing. Positions,
notifications and memory were global: any second user would have seen the
first user's book.

Implemented here:

  A-1  password hashing (PBKDF2-HMAC-SHA256) and JWT issue/verify
  A-2  role-based access control with an explicit permission matrix
  A-3  per-user scoping enforced by a dependency, not by discipline
  A-4  registration, email verification, password reset
  A-5  account deletion and data export
  A-7  refresh-token rotation with reuse detection, and revocation
  A-8  per-user LLM cost budget (FR-510)

No third-party crypto dependency: `hashlib` and `hmac` from the standard
library, so the auth path runs anywhere the platform runs and there is no
signing library to fall out of date.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import asyncio
import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- parameters

PBKDF2_ITERATIONS = 240_000
SALT_BYTES = 16
ACCESS_TTL = timedelta(minutes=15)          # short: a stolen access token expires fast
REFRESH_TTL = timedelta(days=14)
VERIFICATION_TTL = timedelta(hours=24)
RESET_TTL = timedelta(hours=1)
MAX_FAILED_LOGINS = 5
LOCKOUT = timedelta(minutes=15)

MIN_PASSWORD_LENGTH = 12
COMMON_PASSWORDS = {
    "password", "password123", "123456789012", "qwertyuiop12", "letmein12345",
    "administrator", "alphadesk123", "changeme1234",
}


class Role(StrEnum):
    VIEWER = "viewer"       # read published picks only
    TRADER = "trader"       # own portfolio, own alerts
    ADMIN = "admin"         # system operations


PERMISSIONS: dict[Role, set[str]] = {
    Role.VIEWER: {"picks:read", "stocks:read", "accuracy:read"},
    Role.TRADER: {
        "picks:read", "stocks:read", "accuracy:read",
        "portfolio:read", "portfolio:write",
        "notifications:read", "notifications:write",
        "research:run", "analysis:run",
    },
    Role.ADMIN: {
        "picks:read", "stocks:read", "accuracy:read",
        "portfolio:read", "portfolio:write",
        "notifications:read", "notifications:write",
        "research:run", "analysis:run",
        "admin:read", "admin:write", "users:manage", "system:manage",
    },
}


class AuthError(Exception):
    """Authentication or authorisation failure. Never leaks which."""


class TokenExpired(AuthError):
    pass


class TokenReused(AuthError):
    """A refresh token was presented twice - treat the family as compromised."""


# ============================================================ password hashing


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations)
        )
        # constant time: a timing difference leaks the prefix
        return hmac.compare_digest(candidate.hex(), digest_hex)
    except (ValueError, AttributeError):
        return False


def check_password_policy(password: str) -> tuple[bool, str | None]:
    if len(password) < MIN_PASSWORD_LENGTH:
        return False, f"password must be at least {MIN_PASSWORD_LENGTH} characters"
    if password.lower() in COMMON_PASSWORDS:
        return False, "password is too common"
    classes = sum([
        any(c.islower() for c in password),
        any(c.isupper() for c in password),
        any(c.isdigit() for c in password),
        any(not c.isalnum() for c in password),
    ])
    if classes < 3:
        return False, "password needs at least three of: lower, upper, digit, symbol"
    return True, None


# ==================================================================== JWT


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


@dataclass
class SigningKey:
    kid: str
    secret: str
    created_at: datetime


class KeyRing:
    """Supports rotation: sign with the newest key, verify against any live one."""

    def __init__(self, secret: str | None = None) -> None:
        self.keys: dict[str, SigningKey] = {}
        self.active_kid: str = ""
        self.rotate(secret or secrets.token_urlsafe(48))

    def rotate(self, secret: str | None = None) -> str:
        kid = uuid.uuid4().hex[:8]
        self.keys[kid] = SigningKey(kid, secret or secrets.token_urlsafe(48),
                                    datetime.now(timezone.utc))
        self.active_kid = kid
        return kid

    def retire(self, kid: str) -> None:
        """Old tokens stop verifying immediately."""
        self.keys.pop(kid, None)

    @property
    def active(self) -> SigningKey:
        return self.keys[self.active_kid]


def encode_token(payload: dict, key: SigningKey) -> str:
    header = {"alg": "HS256", "typ": "JWT", "kid": key.kid}
    segments = [
        _b64(json.dumps(header, separators=(",", ":")).encode()),
        _b64(json.dumps(payload, separators=(",", ":"), default=str).encode()),
    ]
    signing_input = ".".join(segments).encode()
    signature = hmac.new(key.secret.encode(), signing_input, hashlib.sha256).digest()
    return ".".join(segments + [_b64(signature)])


def decode_token(token: str, keyring: KeyRing, verify_exp: bool = True) -> dict:
    try:
        header_b64, payload_b64, signature_b64 = token.split(".")
        header = json.loads(_unb64(header_b64))
    except (ValueError, json.JSONDecodeError) as exc:
        raise AuthError("malformed token") from exc

    # Refuse "alg": "none" and algorithm confusion outright.
    if header.get("alg") != "HS256":
        raise AuthError(f"unsupported algorithm {header.get('alg')!r}")

    key = keyring.keys.get(header.get("kid", ""))
    if key is None:
        raise AuthError("unknown or retired signing key")

    expected = hmac.new(
        key.secret.encode(), f"{header_b64}.{payload_b64}".encode(), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(_b64(expected), signature_b64):
        raise AuthError("bad signature")

    payload = json.loads(_unb64(payload_b64))
    if verify_exp and payload.get("exp", 0) < time.time():
        raise TokenExpired("token expired")
    return payload


# ==================================================================== users


@dataclass
class User:
    id: str
    email: str
    password_hash: str
    role: Role = Role.TRADER
    verified: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    capital: float = 1_000_000.0
    risk_profile: str = "moderate"
    timezone: str = "Asia/Kolkata"
    llm_budget_usd: float = 10.0
    llm_spent_usd: float = 0.0
    failed_logins: int = 0
    locked_until: datetime | None = None
    deleted_at: datetime | None = None

    @property
    def active(self) -> bool:
        return self.deleted_at is None

    @property
    def locked(self) -> bool:
        return bool(self.locked_until and self.locked_until > datetime.now(timezone.utc))

    def has(self, permission: str) -> bool:
        return permission in PERMISSIONS[self.role]

    @property
    def budget_remaining(self) -> float:
        return max(0.0, self.llm_budget_usd - self.llm_spent_usd)

    def public(self) -> dict:
        return {
            "id": self.id, "email": self.email, "role": self.role.value,
            "verified": self.verified, "capital": self.capital,
            "risk_profile": self.risk_profile, "timezone": self.timezone,
            "llm_budget_usd": self.llm_budget_usd, "llm_spent_usd": round(self.llm_spent_usd, 4),
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class RefreshRecord:
    token_id: str
    user_id: str
    family: str
    expires_at: datetime
    used: bool = False
    revoked: bool = False


def _report_write(task) -> None:
    """A dropped account write must be logged, never swallowed."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log.warning("could not persist account: %s", error)


def _user_to_row(user: User) -> dict:
    return {
        "id": user.id, "email": user.email, "password_hash": user.password_hash,
        "role": str(user.role), "verified": user.verified,
        "risk_profile": user.risk_profile, "capital": user.capital,
        "timezone": user.timezone, "llm_budget_usd": user.llm_budget_usd,
        "llm_spent_usd": user.llm_spent_usd, "failed_logins": user.failed_logins,
        "locked_until": user.locked_until, "deleted_at": user.deleted_at,
        "created_at": user.created_at,
    }


def _user_from_row(row: dict) -> User:
    return User(
        id=row["id"], email=row["email"],
        password_hash=row.get("password_hash") or "",
        role=Role(row.get("role", "trader")),
        verified=bool(row.get("verified", False)),
        created_at=row.get("created_at") or datetime.now(timezone.utc),
        capital=float(row.get("capital", 1_000_000.0)),
        risk_profile=row.get("risk_profile", "moderate"),
        timezone=row.get("timezone", "Asia/Kolkata"),
        llm_budget_usd=float(row.get("llm_budget_usd", 10.0)),
        llm_spent_usd=float(row.get("llm_spent_usd", 0.0)),
        failed_logins=int(row.get("failed_logins", 0)),
        locked_until=row.get("locked_until"),
        deleted_at=row.get("deleted_at"),
    )


class AuthService:
    """User directory, held in memory and written through to the store.

    The dict is the working set because every authenticated request resolves a
    token against it; a database round trip per request would be a poor trade.
    Every mutation is persisted behind it, which is the half that was missing:
    accounts existed only in this process, so a restart erased them and
    `positions.user_id` pointed at rows that were never written.
    """

    def __init__(self, keyring: KeyRing | None = None, store=None) -> None:
        self.keyring = keyring or KeyRing()
        self.store = store
        self.users: dict[str, User] = {}
        self._by_email: dict[str, str] = {}
        self.refresh_tokens: dict[str, RefreshRecord] = {}
        self.verification_tokens: dict[str, tuple[str, datetime]] = {}
        self.reset_tokens: dict[str, tuple[str, datetime]] = {}
        self.audit: list[dict] = []

    # ------------------------------------------------------------ persistence

    def _persist(self, user: User) -> None:
        """Write one account through, without making every caller async.

        Auth is mutated from sync request handlers. Scheduling the write keeps
        the call sites unchanged; with no loop running (tests, the CLI) it is
        executed immediately so it still happens rather than being dropped.
        """
        if self.store is None:
            return

        coroutine = self.store.save_user(_user_to_row(user))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                asyncio.run(coroutine)
            except Exception as exc:
                log.warning("could not persist account %s: %s", user.id, exc)
            return

        task = loop.create_task(coroutine)
        task.add_done_callback(_report_write)

    async def load(self) -> int:
        """Rehydrate accounts at startup.

        Never raises: an unreachable database must degrade to an empty
        directory, not stop the API from coming up.
        """
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_users()
        except Exception as exc:
            log.warning("could not load accounts (%s) - starting empty", exc)
            return 0

        for row in rows:
            try:
                user = _user_from_row(row)
            except Exception as exc:
                log.warning("skipping unreadable account row: %s", exc)
                continue
            self.users[user.id] = user
            if user.active:
                self._by_email[user.email] = user.id

        return len(self.users)

    # ------------------------------------------------------------------ audit

    def _log(self, action: str, user_id: str | None = None, **extra) -> None:
        """A-9 / audit: security-relevant actions are recorded, always."""
        self.audit.append({
            "ts": datetime.now(timezone.utc).isoformat(), "action": action,
            "user_id": user_id, **extra,
        })

    # ------------------------------------------------------------ registration

    def register(self, email: str, password: str, role: Role = Role.TRADER) -> User:
        email = email.strip().lower()
        if email in self._by_email:
            raise AuthError("registration failed")     # no account enumeration
        ok, reason = check_password_policy(password)
        if not ok:
            raise AuthError(reason or "weak password")

        user = User(id=str(uuid.uuid4()), email=email,
                    password_hash=hash_password(password), role=role)
        self.users[user.id] = user
        self._by_email[email] = user.id
        self._persist(user)
        self._log("register", user.id, email=email, role=role.value)
        return user

    def issue_verification(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        self.verification_tokens[token] = (
            user_id, datetime.now(timezone.utc) + VERIFICATION_TTL
        )
        return token

    def verify_email(self, token: str) -> User:
        entry = self.verification_tokens.pop(token, None)
        if entry is None:
            raise AuthError("invalid verification token")
        user_id, expires = entry
        if expires < datetime.now(timezone.utc):
            raise TokenExpired("verification token expired")
        user = self.users[user_id]
        user.verified = True
        self._persist(user)
        self._log("verify_email", user_id)
        return user

    # ---------------------------------------------------------------- login

    def authenticate(self, email: str, password: str) -> User:
        email = email.strip().lower()
        user_id = self._by_email.get(email)
        user = self.users.get(user_id) if user_id else None

        # Hash regardless, so a missing account is not distinguishable by timing.
        stored = user.password_hash if user else hash_password("dummy")
        matched = verify_password(password, stored)

        if user is None or not user.active:
            self._log("login_failed", None, email=email, reason="unknown")
            raise AuthError("invalid credentials")
        if user.locked:
            self._log("login_blocked", user.id, reason="locked")
            raise AuthError("account temporarily locked")
        if not matched:
            user.failed_logins += 1
            if user.failed_logins >= MAX_FAILED_LOGINS:
                user.locked_until = datetime.now(timezone.utc) + LOCKOUT
                self._log("account_locked", user.id, attempts=user.failed_logins)
            # A lockout counter that lives only in this process hands an
            # attacker a fresh set of attempts on every restart - at exactly
            # the moment it is supposed to be holding.
            self._persist(user)
            self._log("login_failed", user.id, reason="bad_password")
            raise AuthError("invalid credentials")

        user.failed_logins = 0
        user.locked_until = None
        self._persist(user)
        self._log("login", user.id)
        return user

    # ---------------------------------------------------------------- tokens

    def issue_tokens(self, user: User, family: str | None = None) -> dict:
        now = datetime.now(timezone.utc)
        access = encode_token(
            {
                "sub": user.id, "email": user.email, "role": user.role.value,
                "type": "access", "iat": int(now.timestamp()),
                "exp": int((now + ACCESS_TTL).timestamp()), "jti": uuid.uuid4().hex,
            },
            self.keyring.active,
        )

        token_id = uuid.uuid4().hex
        family = family or uuid.uuid4().hex
        refresh = encode_token(
            {
                "sub": user.id, "type": "refresh", "jti": token_id, "fam": family,
                "iat": int(now.timestamp()),
                "exp": int((now + REFRESH_TTL).timestamp()),
            },
            self.keyring.active,
        )
        self.refresh_tokens[token_id] = RefreshRecord(
            token_id, user.id, family, now + REFRESH_TTL
        )
        return {
            "access_token": access, "refresh_token": refresh, "token_type": "bearer",
            "expires_in": int(ACCESS_TTL.total_seconds()),
        }

    def refresh(self, refresh_token: str) -> dict:
        """A-7: rotation with reuse detection.

        A refresh token is single-use. Seeing one twice means it leaked, so the
        whole family is revoked rather than just that token.
        """
        payload = decode_token(refresh_token, self.keyring)
        if payload.get("type") != "refresh":
            raise AuthError("not a refresh token")

        record = self.refresh_tokens.get(payload["jti"])
        if record is None or record.revoked:
            raise AuthError("refresh token revoked")

        if record.used:
            self.revoke_family(record.family)
            self._log("refresh_reuse_detected", record.user_id, family=record.family)
            raise TokenReused("refresh token reuse detected - all sessions revoked")

        record.used = True
        user = self.users[record.user_id]
        if not user.active:
            raise AuthError("account is closed")

        self._log("refresh", user.id)
        return self.issue_tokens(user, family=record.family)

    def revoke_family(self, family: str) -> int:
        count = 0
        for record in self.refresh_tokens.values():
            if record.family == family and not record.revoked:
                record.revoked = True
                count += 1
        return count

    def logout(self, refresh_token: str) -> None:
        try:
            payload = decode_token(refresh_token, self.keyring, verify_exp=False)
        except AuthError:
            return
        record = self.refresh_tokens.get(payload.get("jti", ""))
        if record:
            self.revoke_family(record.family)
            self._log("logout", record.user_id)

    def current_user(self, access_token: str) -> User:
        payload = decode_token(access_token, self.keyring)
        if payload.get("type") != "access":
            raise AuthError("not an access token")
        user = self.users.get(payload["sub"])
        if user is None or not user.active:
            raise AuthError("account not found")
        return user

    # -------------------------------------------------------- password reset

    def request_reset(self, email: str) -> str | None:
        user_id = self._by_email.get(email.strip().lower())
        if user_id is None:
            return None            # silent: no account enumeration
        token = secrets.token_urlsafe(32)
        self.reset_tokens[token] = (user_id, datetime.now(timezone.utc) + RESET_TTL)
        self._log("reset_requested", user_id)
        return token

    def reset_password(self, token: str, new_password: str) -> User:
        entry = self.reset_tokens.pop(token, None)
        if entry is None:
            raise AuthError("invalid reset token")
        user_id, expires = entry
        if expires < datetime.now(timezone.utc):
            raise TokenExpired("reset token expired")

        ok, reason = check_password_policy(new_password)
        if not ok:
            raise AuthError(reason or "weak password")

        user = self.users[user_id]
        user.password_hash = hash_password(new_password)
        user.failed_logins = 0
        user.locked_until = None
        self._persist(user)
        # A reset must end every existing session.
        for record in self.refresh_tokens.values():
            if record.user_id == user_id:
                record.revoked = True
        self._log("password_reset", user_id)
        return user

    # ------------------------------------------------------ account lifecycle

    def delete_account(self, user_id: str) -> dict:
        """A-5: soft delete, sessions revoked, PII cleared."""
        user = self.users.get(user_id)
        if user is None:
            raise AuthError("account not found")
        user.deleted_at = datetime.now(timezone.utc)
        self._persist(user)
        user.email = f"deleted-{user.id[:8]}@invalid"
        user.password_hash = ""
        self._by_email = {e: i for e, i in self._by_email.items() if i != user_id}
        for record in self.refresh_tokens.values():
            if record.user_id == user_id:
                record.revoked = True
        self._log("account_deleted", user_id)
        return {"deleted": user_id}

    def export_account(self, user_id: str) -> dict:
        user = self.users.get(user_id)
        if user is None:
            raise AuthError("account not found")
        return {
            "user": user.public(),
            "audit": [a for a in self.audit if a.get("user_id") == user_id],
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

    # --------------------------------------------------------------- budget

    def charge_llm(self, user_id: str, usd: float) -> tuple[bool, str | None]:
        """FR-510: a soft cap degrades to algo-only, a hard cap refuses."""
        user = self.users.get(user_id)
        if user is None:
            return False, "unknown user"
        if user.llm_spent_usd + usd > user.llm_budget_usd:
            self._log("llm_budget_exceeded", user_id, requested=usd)
            return False, (
                f"LLM budget exhausted (${user.llm_spent_usd:.2f} of "
                f"${user.llm_budget_usd:.2f}) - continuing in algo-only mode"
            )
        user.llm_spent_usd += usd
        return True, None


def require(user: User, permission: str) -> None:
    """A-2: raise rather than return, so a missing check cannot pass silently."""
    if not user.has(permission):
        raise AuthError(f"role '{user.role.value}' lacks '{permission}'")


def owns(user: User, owner_id: str | None) -> None:
    """A-3: admins may cross the boundary; nobody else may."""
    if owner_id is None:
        return
    if user.id != owner_id and user.role is not Role.ADMIN:
        raise AuthError("resource belongs to another user")

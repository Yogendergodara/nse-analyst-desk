"""Auth tests (GAPS §6, A-1 … A-9).

Attack-shaped where it matters: forged tokens, algorithm confusion, refresh
reuse, account enumeration, cross-user access.
"""

from __future__ import annotations

import base64
import json
import time

import pytest

from alphadesk.security.auth import (
    AuthError, AuthService, KeyRing, Role, TokenExpired, TokenReused,
    check_password_policy, decode_token, encode_token, hash_password, owns, require,
    verify_password,
)

GOOD_PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture
def service():
    return AuthService()


@pytest.fixture
def user(service):
    return service.register("trader@example.com", GOOD_PASSWORD)


# ------------------------------------------------------------------ hashing


def test_password_hashing_round_trips():
    stored = hash_password(GOOD_PASSWORD)
    assert verify_password(GOOD_PASSWORD, stored)
    assert not verify_password("wrong", stored)


def test_hashes_are_salted_so_two_users_differ():
    assert hash_password(GOOD_PASSWORD) != hash_password(GOOD_PASSWORD)


def test_the_plaintext_never_appears_in_the_hash():
    assert GOOD_PASSWORD not in hash_password(GOOD_PASSWORD)


def test_a_malformed_hash_fails_closed():
    assert not verify_password("x", "garbage")
    assert not verify_password("x", "")


@pytest.mark.parametrize(
    "password,reason",
    [
        ("short1!A", "at least"),
        ("password123", "at least"),
        ("alllowercaseletters", "three of"),
        ("ALLUPPERCASELETTERS", "three of"),
        ("123456789012345678", "three of"),
    ],
)
def test_weak_passwords_are_refused(password, reason):
    ok, message = check_password_policy(password)
    assert not ok and reason in message


def test_a_strong_password_is_accepted():
    assert check_password_policy(GOOD_PASSWORD)[0]


# ------------------------------------------------------------------ tokens


def test_a_token_round_trips():
    ring = KeyRing("secret-key-for-tests")
    token = encode_token({"sub": "u1", "exp": time.time() + 60}, ring.active)
    assert decode_token(token, ring)["sub"] == "u1"


def test_a_tampered_payload_is_rejected():
    """The signature is the whole point."""
    ring = KeyRing("secret-key-for-tests")
    token = encode_token({"sub": "u1", "role": "trader", "exp": time.time() + 60}, ring.active)

    header, payload, signature = token.split(".")
    decoded = json.loads(base64.urlsafe_b64decode(payload + "=="))
    decoded["role"] = "admin"                       # privilege escalation attempt
    forged = base64.urlsafe_b64encode(
        json.dumps(decoded, separators=(",", ":")).encode()
    ).decode().rstrip("=")

    with pytest.raises(AuthError, match="signature"):
        decode_token(f"{header}.{forged}.{signature}", ring)


def test_alg_none_is_refused():
    """Algorithm confusion: an unsigned token must never verify."""
    ring = KeyRing("secret")
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "none", "typ": "JWT", "kid": ring.active_kid}).encode()
    ).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"sub": "admin", "exp": time.time() + 60}).encode()
    ).decode().rstrip("=")

    with pytest.raises(AuthError, match="algorithm"):
        decode_token(f"{header}.{payload}.", ring)


def test_a_token_signed_with_another_key_is_refused():
    a, b = KeyRing("key-a"), KeyRing("key-b")
    token = encode_token({"sub": "u1", "exp": time.time() + 60}, a.active)
    with pytest.raises(AuthError):
        decode_token(token, b)


def test_an_expired_token_is_refused():
    ring = KeyRing("secret")
    token = encode_token({"sub": "u1", "exp": time.time() - 10}, ring.active)
    with pytest.raises(TokenExpired):
        decode_token(token, ring)


def test_a_malformed_token_is_refused():
    ring = KeyRing("secret")
    for bad in ["", "abc", "a.b", "a.b.c.d"]:
        with pytest.raises(AuthError):
            decode_token(bad, ring)


def test_key_rotation_keeps_old_tokens_valid_until_retired():
    ring = KeyRing("first")
    token = encode_token({"sub": "u1", "exp": time.time() + 60}, ring.active)
    old_kid = ring.active_kid

    ring.rotate("second")
    assert decode_token(token, ring)["sub"] == "u1", "rotation must not log everyone out"

    ring.retire(old_kid)
    with pytest.raises(AuthError, match="retired"):
        decode_token(token, ring)


# ------------------------------------------------------------ registration


def test_registration_and_login(service):
    user = service.register("a@example.com", GOOD_PASSWORD)
    assert user.role is Role.TRADER and not user.verified
    assert service.authenticate("a@example.com", GOOD_PASSWORD).id == user.id


def test_email_is_normalised(service):
    service.register("Mixed@Example.COM", GOOD_PASSWORD)
    assert service.authenticate("mixed@example.com", GOOD_PASSWORD)


def test_duplicate_registration_does_not_reveal_the_account(service):
    service.register("a@example.com", GOOD_PASSWORD)
    with pytest.raises(AuthError) as exc:
        service.register("a@example.com", GOOD_PASSWORD)
    assert "exists" not in str(exc.value).lower(), "must not confirm the address is taken"


def test_login_failure_is_identical_for_unknown_and_wrong_password(service):
    service.register("a@example.com", GOOD_PASSWORD)
    with pytest.raises(AuthError) as wrong:
        service.authenticate("a@example.com", "Wrong!Password123")
    with pytest.raises(AuthError) as unknown:
        service.authenticate("nobody@example.com", GOOD_PASSWORD)
    assert str(wrong.value) == str(unknown.value)


def test_repeated_failures_lock_the_account(service, user):
    for _ in range(5):
        with pytest.raises(AuthError):
            service.authenticate(user.email, "Wrong!Password123")

    assert user.locked
    with pytest.raises(AuthError, match="locked"):
        service.authenticate(user.email, GOOD_PASSWORD)


def test_a_successful_login_clears_the_failure_count(service, user):
    for _ in range(3):
        with pytest.raises(AuthError):
            service.authenticate(user.email, "Wrong!Password123")
    service.authenticate(user.email, GOOD_PASSWORD)
    assert user.failed_logins == 0


def test_email_verification(service, user):
    assert not user.verified
    assert service.verify_email(service.issue_verification(user.id)).verified


def test_a_verification_token_is_single_use(service, user):
    token = service.issue_verification(user.id)
    service.verify_email(token)
    with pytest.raises(AuthError):
        service.verify_email(token)


# ------------------------------------------------------------ refresh flow


def test_access_and_refresh_are_issued(service, user):
    tokens = service.issue_tokens(user)
    assert tokens["token_type"] == "bearer"
    assert service.current_user(tokens["access_token"]).id == user.id


def test_a_refresh_token_cannot_be_used_as_an_access_token(service, user):
    tokens = service.issue_tokens(user)
    with pytest.raises(AuthError, match="not an access token"):
        service.current_user(tokens["refresh_token"])


def test_refreshing_rotates_the_token(service, user):
    first = service.issue_tokens(user)
    second = service.refresh(first["refresh_token"])
    assert second["refresh_token"] != first["refresh_token"]
    assert service.current_user(second["access_token"]).id == user.id


def test_reusing_a_refresh_token_revokes_the_whole_family(service, user):
    """A-7. Seeing a single-use token twice means it leaked."""
    first = service.issue_tokens(user)
    second = service.refresh(first["refresh_token"])

    with pytest.raises(TokenReused):
        service.refresh(first["refresh_token"])

    # the attacker's replay also kills the legitimate session
    with pytest.raises(AuthError):
        service.refresh(second["refresh_token"])


def test_logout_revokes_the_session(service, user):
    tokens = service.issue_tokens(user)
    service.logout(tokens["refresh_token"])
    with pytest.raises(AuthError):
        service.refresh(tokens["refresh_token"])


def test_logout_with_a_junk_token_is_harmless(service):
    service.logout("not-a-token")


# ---------------------------------------------------------- password reset


def test_reset_changes_the_password_and_ends_sessions(service, user):
    tokens = service.issue_tokens(user)
    service.reset_password(service.request_reset(user.email), "N3w!Passphrase99")

    assert service.authenticate(user.email, "N3w!Passphrase99")
    with pytest.raises(AuthError):
        service.authenticate(user.email, GOOD_PASSWORD)
    with pytest.raises(AuthError):
        service.refresh(tokens["refresh_token"])


def test_reset_for_an_unknown_address_reveals_nothing(service):
    assert service.request_reset("nobody@example.com") is None


def test_a_reset_token_is_single_use(service, user):
    token = service.request_reset(user.email)
    service.reset_password(token, "N3w!Passphrase99")
    with pytest.raises(AuthError):
        service.reset_password(token, "An0ther!Passphrase")


def test_reset_enforces_the_password_policy(service, user):
    with pytest.raises(AuthError):
        service.reset_password(service.request_reset(user.email), "weak")


def test_reset_unlocks_a_locked_account(service, user):
    for _ in range(5):
        with pytest.raises(AuthError):
            service.authenticate(user.email, "Wrong!Password123")
    assert user.locked

    service.reset_password(service.request_reset(user.email), "N3w!Passphrase99")
    assert not user.locked


# ------------------------------------------------------------------ RBAC


@pytest.mark.parametrize(
    "role,permission,allowed",
    [
        (Role.VIEWER, "picks:read", True),
        (Role.VIEWER, "portfolio:write", False),
        (Role.VIEWER, "admin:read", False),
        (Role.TRADER, "portfolio:write", True),
        (Role.TRADER, "admin:read", False),
        (Role.TRADER, "users:manage", False),
        (Role.ADMIN, "users:manage", True),
        (Role.ADMIN, "portfolio:write", True),
    ],
)
def test_role_permissions(service, role, permission, allowed):
    user = service.register(f"{role.value}@example.com", GOOD_PASSWORD, role=role)
    assert user.has(permission) is allowed


def test_require_raises_rather_than_returning_false(service):
    viewer = service.register("v@example.com", GOOD_PASSWORD, role=Role.VIEWER)
    require(viewer, "picks:read")
    with pytest.raises(AuthError, match="lacks"):
        require(viewer, "portfolio:write")


def test_a_user_cannot_reach_another_users_resource(service):
    a = service.register("a@example.com", GOOD_PASSWORD)
    b = service.register("b@example.com", GOOD_PASSWORD)

    owns(a, a.id)
    with pytest.raises(AuthError, match="another user"):
        owns(a, b.id)


def test_an_admin_may_cross_the_boundary(service):
    admin = service.register("admin@example.com", GOOD_PASSWORD, role=Role.ADMIN)
    other = service.register("other@example.com", GOOD_PASSWORD)
    owns(admin, other.id)


def test_unowned_resources_are_public(service, user):
    owns(user, None)


# -------------------------------------------------------- account lifecycle


def test_deleting_an_account_clears_pii_and_ends_sessions(service, user):
    tokens = service.issue_tokens(user)
    service.delete_account(user.id)

    assert not user.active
    assert "@invalid" in user.email and user.password_hash == ""
    with pytest.raises(AuthError):
        service.authenticate("trader@example.com", GOOD_PASSWORD)
    with pytest.raises(AuthError):
        service.refresh(tokens["refresh_token"])


def test_a_deleted_users_access_token_stops_working(service, user):
    tokens = service.issue_tokens(user)
    service.delete_account(user.id)
    with pytest.raises(AuthError):
        service.current_user(tokens["access_token"])


def test_export_returns_the_users_own_data(service, user):
    service.issue_tokens(user)
    export = service.export_account(user.id)
    assert export["user"]["email"] == user.email
    assert all(entry["user_id"] == user.id for entry in export["audit"])


# ------------------------------------------------------------------ budget


def test_llm_spend_is_charged_against_the_budget(service, user):
    user.llm_budget_usd = 1.0
    ok, _ = service.charge_llm(user.id, 0.4)
    assert ok and user.budget_remaining == pytest.approx(0.6)


def test_exceeding_the_budget_degrades_rather_than_failing(service, user):
    user.llm_budget_usd = 0.5
    service.charge_llm(user.id, 0.4)
    ok, message = service.charge_llm(user.id, 0.4)
    assert not ok and "algo-only" in message


# ------------------------------------------------------------------ audit


def test_security_events_are_audited(service, user):
    with pytest.raises(AuthError):
        service.authenticate(user.email, "Wrong!Password123")
    service.authenticate(user.email, GOOD_PASSWORD)

    actions = [entry["action"] for entry in service.audit]
    assert "register" in actions
    assert "login_failed" in actions
    assert "login" in actions


def test_refresh_reuse_is_audited(service, user):
    tokens = service.issue_tokens(user)
    service.refresh(tokens["refresh_token"])
    with pytest.raises(TokenReused):
        service.refresh(tokens["refresh_token"])
    assert any(e["action"] == "refresh_reuse_detected" for e in service.audit)

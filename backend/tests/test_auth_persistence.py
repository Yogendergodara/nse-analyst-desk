"""Accounts survive a restart (GAPS A-1).

`AuthService` kept users in a Python dict and nothing wrote them anywhere. Two
failures that looked unrelated came from that one fact:

  * every restart wiped every account, so people re-registered constantly
  * adding a position returned 500 with a ForeignKeyViolationError, because
    `positions.user_id` referenced a `users` row that was never inserted

The second stayed hidden until positions became owner-scoped — before that they
carried no `user_id`, so the foreign key was never exercised.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from alphadesk.data.store import MemoryStore
from alphadesk.security.auth import AuthError, AuthService, Role

PASSWORD = "Str0ng!Passphrase42"


def run(coroutine):
    return asyncio.run(coroutine)


def _restarted(store) -> AuthService:
    """A brand-new process, reading the same store."""
    service = AuthService(store=store)
    run(service.load())
    return service


# ===========================================================================
# the account itself
# ===========================================================================


def test_an_account_is_written_when_it_is_created():
    store = MemoryStore()
    AuthService(store=store).register("a@example.com", PASSWORD)

    assert len(run(store.get_users())) == 1


def test_you_can_log_in_after_a_restart():
    """The headline failure: every restart forced everyone to re-register."""
    store = MemoryStore()
    original = AuthService(store=store).register("a@example.com", PASSWORD)

    after = _restarted(store).authenticate("a@example.com", PASSWORD)

    assert after.id == original.id


def test_the_password_still_verifies_after_a_restart():
    """The hash has to survive, not just the row."""
    store = MemoryStore()
    AuthService(store=store).register("a@example.com", PASSWORD)

    service = _restarted(store)
    with pytest.raises(AuthError):
        service.authenticate("a@example.com", "wrong-password")
    assert service.authenticate("a@example.com", PASSWORD)


def test_the_role_survives():
    """An admin demoted to trader by a restart is a broken permission model."""
    store = MemoryStore()
    admin = AuthService(store=store).register("boss@example.com", PASSWORD, role=Role.ADMIN)

    assert _restarted(store).users[admin.id].role is Role.ADMIN


def test_profile_fields_survive():
    store = MemoryStore()
    service = AuthService(store=store)
    user = service.register("a@example.com", PASSWORD)
    user.capital = 250_000.0
    user.timezone = "Europe/London"
    user.risk_profile = "aggressive"
    service._persist(user)

    restored = _restarted(store).users[user.id]

    assert restored.capital == 250_000.0
    assert restored.timezone == "Europe/London"
    assert restored.risk_profile == "aggressive"


def test_verification_survives():
    """A restart must not un-verify an address someone already confirmed — nor
    silently verify one nobody did."""
    store = MemoryStore()
    service = AuthService(store=store)
    verified = service.register("v@example.com", PASSWORD)
    verified.verified = True
    service._persist(verified)
    unverified = service.register("u@example.com", PASSWORD)

    after = _restarted(store)

    assert after.users[verified.id].verified is True
    assert after.users[unverified.id].verified is False


# ===========================================================================
# the security state, which matters most
# ===========================================================================


def test_a_lockout_survives_a_restart():
    """Held only in memory, a restart clears the counter and hands an attacker
    a fresh set of attempts — at exactly the moment it is meant to be holding."""
    store = MemoryStore()
    service = AuthService(store=store)
    user = service.register("target@example.com", PASSWORD)

    for _ in range(10):
        with pytest.raises(AuthError):
            service.authenticate("target@example.com", "wrong")

    assert _restarted(store).users[user.id].locked


def test_a_successful_login_clears_the_counter_durably():
    store = MemoryStore()
    service = AuthService(store=store)
    user = service.register("a@example.com", PASSWORD)

    with pytest.raises(AuthError):
        service.authenticate("a@example.com", "wrong")
    service.authenticate("a@example.com", PASSWORD)

    assert _restarted(store).users[user.id].failed_logins == 0


def test_a_deleted_account_stays_deleted():
    """A restart resurrecting a closed account would be a data-protection
    failure, not a convenience bug."""
    store = MemoryStore()
    service = AuthService(store=store)
    user = service.register("gone@example.com", PASSWORD)
    service.delete_account(user.id)

    after = _restarted(store)

    assert after.users[user.id].deleted_at is not None
    assert "gone@example.com" not in after._by_email


def test_the_email_index_is_rebuilt():
    """Without it a restored account exists but cannot be found by email, so
    login fails and re-registration is refused — the worst of both."""
    store = MemoryStore()
    AuthService(store=store).register("a@example.com", PASSWORD)

    assert "a@example.com" in _restarted(store)._by_email


def test_a_restored_email_cannot_be_registered_twice():
    store = MemoryStore()
    AuthService(store=store).register("a@example.com", PASSWORD)

    with pytest.raises(AuthError):
        _restarted(store).register("a@example.com", PASSWORD)


# ===========================================================================
# degrading
# ===========================================================================


def test_no_store_still_works():
    """The in-memory deployment must not require a database."""
    service = AuthService()
    user = service.register("a@example.com", PASSWORD)

    assert service.authenticate("a@example.com", PASSWORD).id == user.id
    assert run(service.load()) == 0


def test_an_unreadable_store_does_not_stop_startup():
    class _Broken:
        async def get_users(self):
            raise ConnectionError("database is down")

    service = AuthService(store=_Broken())
    assert run(service.load()) == 0
    assert service.users == {}


def test_a_failed_write_is_logged_and_the_request_still_succeeds(caplog):
    class _Broken:
        async def save_user(self, user):
            raise ConnectionError("database is down")

    service = AuthService(store=_Broken())
    with caplog.at_level("WARNING"):
        user = service.register("a@example.com", PASSWORD)

    assert any("persist" in r.message.lower() for r in caplog.records)
    assert service.authenticate("a@example.com", PASSWORD).id == user.id


def test_an_unreadable_row_is_skipped_not_fatal():
    """One corrupt account must not stop every other account from loading."""
    store = MemoryStore()
    run(store.save_user({"id": "not-a-uuid", "email": "bad@example.com", "role": "nope"}))
    AuthService(store=store).register("good@example.com", PASSWORD)

    service = _restarted(store)
    assert "good@example.com" in service._by_email


def test_writes_happen_inside_a_running_loop_too():
    """Request handlers run inside a loop; tests and the CLI do not. Both must
    actually write rather than dropping the coroutine."""
    store = MemoryStore()

    async def inside_a_loop():
        AuthService(store=store).register("a@example.com", PASSWORD)
        await asyncio.sleep(0)
        return await store.get_users()

    assert len(asyncio.run(inside_a_loop())) == 1


# ===========================================================================
# the symptom that started it
# ===========================================================================


def test_a_persisted_account_can_own_a_position():
    """`positions.user_id` has a foreign key to `users`. With accounts held only
    in memory the row was never there, so every insert failed with a
    ForeignKeyViolationError — a 500 on the most ordinary action in the product.
    """
    from alphadesk.services.portfolio import PortfolioService

    store = MemoryStore()
    user = AuthService(store=store).register("owner@example.com", PASSWORD)

    async def go():
        service = PortfolioService(store)
        await service.add("TCS", 10, 3500.0, user_id=user.id)
        return await service.all(user_id=user.id), await store.get_users()

    positions, users = run(go())

    assert len(positions) == 1
    assert positions[0].user_id == user.id
    assert users[0]["id"] == user.id, "the owner must exist in the store"


def test_the_stored_row_carries_everything_needed_to_rebuild_the_user():
    store = MemoryStore()
    service = AuthService(store=store)
    user = service.register("a@example.com", PASSWORD)
    user.locked_until = datetime.now(timezone.utc) + timedelta(minutes=5)
    service._persist(user)

    row = run(store.get_users())[0]

    for field in (
        "id", "email", "password_hash", "role", "verified", "capital",
        "timezone", "failed_logins", "locked_until", "created_at",
    ):
        assert field in row, field

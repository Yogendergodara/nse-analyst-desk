"""Notification channels as the running app registers them (GAPS N-3).

The register once said the Email/Telegram/Webhook channels were "written but
never registered". They are - but only when configured, and nothing pinned that.
A refactor that dropped the `register()` call would leave every unit test green
(they construct the channels themselves) while a CRITICAL alert reached nobody.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.config import settings


def _channels(monkeypatch, **overrides) -> set[str]:
    for name, value in overrides.items():
        monkeypatch.setattr(settings, name, value)
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app):
        return set(app_module.STATE["dispatcher"].channels)


def test_a_configured_channel_is_registered_with_the_running_app(monkeypatch):
    """The headline failure: email is configured and alerts never go out."""
    names = _channels(
        monkeypatch,
        smtp_host="smtp.example.test", notify_email_to="ops@example.test",
        telegram_webhook_url="https://hooks.example.test/tg",
    )
    assert {"in_app", "email", "telegram"} <= names


def test_an_unconfigured_channel_is_absent_rather_than_failing(monkeypatch):
    """Registering an unconfigured channel would fail every CRITICAL delivery
    and read as an outage. Absent is the honest state."""
    names = _channels(
        monkeypatch, smtp_host="", notify_email_to="", telegram_webhook_url="",
        vapid_public_key="", vapid_private_key="",
    )
    assert names == {"in_app"}

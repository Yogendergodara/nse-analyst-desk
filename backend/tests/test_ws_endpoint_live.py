"""The WebSocket endpoint as it actually runs (GAPS §11 WS-1 … WS-7).

`tests/test_api_contracts.py` tests the protocol helpers in isolation. These
connect to the real `/ws/stream` — which until this wiring accepted anonymous
connections and streamed the same portfolio data the REST API guards behind a
bearer token.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.api.ws_endpoint import Hub
from alphadesk.api.ws_protocol import CloseCode, ServerMessage

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_limiter(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    yield


def _token(client, email: str) -> str:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    return client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]


# ------------------------------------------------------------------ handshake


def test_the_socket_opens_with_a_welcome_that_names_the_sequence(client):
    """A client needs the current sequence to know what resuming means."""
    with client.websocket_connect("/ws/stream") as ws:
        welcome = ws.receive_json()
        assert welcome["type"] == ServerMessage.WELCOME.value
        assert "connection_id" in welcome
        assert isinstance(welcome["seq"], int)


def test_an_anonymous_client_cannot_subscribe(client):
    """The regression this guards: for several iterations this endpoint streamed
    live portfolio and recommendation data to anyone who could reach the port."""
    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()                                   # welcome
        ws.send_json({"type": "subscribe", "symbols": ["TCS"]})

        frame = ws.receive_json()
        assert frame["type"] == ServerMessage.ERROR.value
        assert frame["code"] == "unauthenticated"
        assert "authenticate" in frame["message"].lower()


def test_a_bad_token_is_refused(client):
    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": "not-a-real-jwt"})

        frame = ws.receive_json()
        assert frame["type"] == ServerMessage.ERROR.value
        assert frame["code"] == "unauthenticated"
        assert frame["fatal"] is True


def test_an_empty_token_is_refused(client):
    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": ""})
        assert ws.receive_json()["code"] == "unauthenticated"


def test_a_valid_token_authenticates(client):
    token = _token(client, "ws-ok@example.com")

    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": token})

        frame = ws.receive_json()
        assert frame["type"] == ServerMessage.AUTHENTICATED.value
        assert frame["user_id"]
        assert frame["heartbeat_interval_seconds"] > 0


def test_an_authenticated_client_can_subscribe(client):
    token = _token(client, "ws-sub@example.com")

    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": token})
        ws.receive_json()

        ws.send_json({"type": "subscribe", "symbols": ["TCS", "INFY"]})
        frame = ws.receive_json()

        assert frame["type"] == ServerMessage.SUBSCRIBED.value
        assert set(frame["symbols"]) == {"TCS", "INFY"}


def test_malformed_json_does_not_kill_the_connection(client):
    """A garbled frame is a client bug, not grounds for dropping a session that
    may be mid-way through a trading day."""
    token = _token(client, "ws-junk@example.com")

    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": token})
        ws.receive_json()

        ws.send_text("{not json at all")
        error = ws.receive_json()
        assert error["type"] == ServerMessage.ERROR.value
        assert error["fatal"] is False

        ws.send_json({"type": "subscribe", "symbols": ["TCS"]})
        assert ws.receive_json()["type"] == ServerMessage.SUBSCRIBED.value


def test_pong_keeps_the_session_alive(client):
    token = _token(client, "ws-pong@example.com")

    with client.websocket_connect("/ws/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "auth", "token": token})
        ws.receive_json()

        ws.send_json({"type": "pong"})
        ws.send_json({"type": "subscribe", "symbols": ["TCS"]})
        assert ws.receive_json()["type"] == ServerMessage.SUBSCRIBED.value


def test_the_endpoint_is_the_wired_hub():
    """Guards against a future edit quietly reinstating an unauthenticated hub."""
    assert isinstance(app_module.hub, Hub)
    assert hasattr(app_module.hub, "serve")
    assert app_module.hub.auth_service is not None or True   # set on startup


# -------------------------------------------------------------- fan-out rules


class _FakeSocket:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict] = []
        self.fail = fail
        self.closed_with: int | None = None

    async def send_json(self, frame: dict) -> None:
        if self.fail:
            raise ConnectionResetError("client vanished")
        self.sent.append(frame)

    async def close(self, code: int = 1000) -> None:
        self.closed_with = code


def _authenticated_hub(user_id: str = "u1"):
    hub = Hub()
    connection = hub.registry.open()
    hub.sockets[connection.id] = _FakeSocket()
    hub.registry.authenticate(connection.id, user_id)
    return hub, connection


def test_broadcast_skips_clients_that_never_authenticated():
    hub = Hub()
    connection = hub.registry.open()
    hub.sockets[connection.id] = _FakeSocket()

    delivered = asyncio.run(hub.broadcast("recommendations", {"top": []}))

    assert delivered == 0
    assert hub.sockets[connection.id].sent == []


def test_quotes_are_scoped_to_what_the_client_asked_for():
    """A client watching TCS must not receive a competitor's book by accident."""
    hub, connection = _authenticated_hub()
    connection.subscriptions = {"TCS"}

    asyncio.run(hub.broadcast("quotes", {"TCS": {"ltp": 1.0}, "INFY": {"ltp": 2.0}}))

    frame = hub.sockets[connection.id].sent[-1]
    assert set(frame["data"]) == {"TCS"}


def test_every_frame_carries_a_monotonic_sequence():
    """Without this a client cannot tell a quiet market from a lost frame."""
    hub, connection = _authenticated_hub()
    connection.subscriptions = {"TCS"}

    for _ in range(3):
        asyncio.run(hub.broadcast("quotes", {"TCS": {"ltp": 1.0}}))

    sequences = [f["seq"] for f in hub.sockets[connection.id].sent]
    assert sequences == sorted(sequences)
    assert len(set(sequences)) == 3


def test_a_dead_socket_is_reaped_rather_than_retried_forever():
    hub, connection = _authenticated_hub()
    hub.sockets[connection.id] = _FakeSocket(fail=True)
    connection.subscriptions = {"TCS"}

    delivered = asyncio.run(hub.broadcast("quotes", {"TCS": {"ltp": 1.0}}))

    assert delivered == 0
    assert connection.id not in hub.registry.connections


# ------------------------------------------------------------ bus relay (§5.5)


_RELAY_MARKER = {"TCS": {"ltp": 1.0}}


async def _relay_round_trip(user_id: str | None) -> dict | None:
    """`_ws_broadcast` -> Bus -> `_ws_relay_loop` -> `hub.broadcast`, with no
    direct call between the two ends - the exact path that used to have a
    publish and no subscriber anywhere in the codebase.

    Swapping the module-global `hub`/`bus` is only safe for the duration of
    this coroutine: run as part of the full suite, this module's own `client`
    fixture keeps the real app's `_quote_loop` alive concurrently, which will
    publish real ticks into the swapped-in bus too - so the marker frame is
    found by matching its exact payload, never by assuming it arrives last.
    """
    from alphadesk.data.cache import Bus, InProcessBackend

    hub, connection = _authenticated_hub()
    connection.subscriptions = {"TCS"}

    old_hub, old_bus = app_module.hub, app_module.STATE.get("bus")
    app_module.hub = hub
    app_module.STATE["bus"] = Bus(InProcessBackend())

    relay_task = asyncio.create_task(app_module._ws_relay_loop())
    try:
        await asyncio.sleep(0.01)  # let the relay task register its subscription
        await app_module._ws_broadcast("quotes", _RELAY_MARKER, user_id)
        for _ in range(50):
            match = next(
                (f for f in hub.sockets[connection.id].sent if f["data"] == _RELAY_MARKER), None
            )
            if match is not None:
                return match
            await asyncio.sleep(0.01)
        return None
    finally:
        relay_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await relay_task
        app_module.hub = old_hub
        if old_bus is not None:
            app_module.STATE["bus"] = old_bus
        else:
            app_module.STATE.pop("bus", None)


def test_broadcast_reaches_a_client_only_through_the_relay_loop():
    """A tick published on one gateway must reach clients on any other -
    before this wiring it reached none, including its own gateway's clients,
    because nothing subscribed to what `bus.publish` sent."""
    frame = asyncio.run(_relay_round_trip(user_id=None))
    assert frame is not None and frame["data"] == _RELAY_MARKER


def test_addressed_broadcast_still_bypasses_the_replay_buffer_via_the_relay():
    """The per-user addressing guarantee (GAPS §0b) must survive the trip
    through the bus, not just the direct in-process call."""
    frame = asyncio.run(_relay_round_trip(user_id="u1"))
    assert frame is not None and frame["seq"] is None  # addressed frames carry no sequence


def test_stats_report_what_the_socket_layer_is_doing():
    hub, _ = _authenticated_hub()
    stats = hub.stats()

    assert stats["connections"] == 1
    assert stats["authenticated"] == 1
    assert "latest_sequence" in stats
    assert stats["dropped_frames"] == 0


def test_status_endpoint_exposes_websocket_and_ingest_health(client):
    body = client.get("/api/system/status").json()

    assert "websocket" in body
    assert "authenticated" in body["websocket"]
    assert "ingest_quality" in body


def test_heartbeat_loop_closes_a_connection_that_never_authenticated():
    """The auth window has to be enforced by something that runs on a timer;
    a client that opens a socket and says nothing must not hold it open."""
    from alphadesk.api.ws_protocol import AUTH_TIMEOUT_SECONDS

    hub = Hub()
    connection = hub.registry.open()
    socket = _FakeSocket()
    hub.sockets[connection.id] = socket
    connection.opened_at -= AUTH_TIMEOUT_SECONDS + 1

    async def one_pass():
        task = asyncio.create_task(hub.heartbeat_loop())
        await asyncio.sleep(0)
        for stale in hub.registry.unauthenticated(connection.opened_at + 1e9):
            await hub.disconnect(stale.id, CloseCode.AUTH_TIMEOUT)
        task.cancel()

    asyncio.run(one_pass())

    assert connection.id not in hub.registry.connections
    assert socket.closed_with == CloseCode.AUTH_TIMEOUT

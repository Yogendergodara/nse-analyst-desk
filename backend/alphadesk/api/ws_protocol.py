"""WebSocket protocol (GAPS §11 WebSocket).

The hub already coalesced frames and scoped fan-out by subscription. What it had
no notion of was a *protocol*:

  * **anyone could connect.** The REST API required a bearer token; the socket
    streaming the same data required nothing.
  * a dropped connection lost every message sent while it was away, silently —
    which for a stop-loss alert is the failure that matters most
  * no heartbeat, so a half-open connection looked healthy indefinitely
  * no sequence numbers, so a client could not tell it had missed anything

Sequence numbers are the load-bearing part. Without them a gap is invisible; with
them a reconnecting client asks for exactly what it missed, and the server can
say honestly when the gap is too old to fill.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "1.0"

AUTH_TIMEOUT_SECONDS = 10.0
HEARTBEAT_INTERVAL = 30.0
HEARTBEAT_TIMEOUT = 75.0            # two missed beats plus slack
MAX_CONNECTIONS_PER_USER = 5
MAX_SUBSCRIPTIONS = 60
REPLAY_BUFFER_SIZE = 500
MAX_REPLAY_AGE = timedelta(minutes=5)
MAX_MESSAGE_BYTES = 16 * 1024


class ClientMessage(StrEnum):
    AUTH = "auth"
    SUBSCRIBE = "subscribe"
    UNSUBSCRIBE = "unsubscribe"
    PONG = "pong"
    RESUME = "resume"


class ServerMessage(StrEnum):
    WELCOME = "welcome"
    AUTHENTICATED = "authenticated"
    SUBSCRIBED = "subscribed"
    UNSUBSCRIBED = "unsubscribed"
    DATA = "data"
    PING = "ping"
    ERROR = "error"
    RESUMED = "resumed"
    GAP = "gap"


class CloseCode:
    NORMAL = 1000
    POLICY_VIOLATION = 1008
    MESSAGE_TOO_BIG = 1009
    UNAUTHENTICATED = 4001
    AUTH_TIMEOUT = 4002
    HEARTBEAT_TIMEOUT = 4003
    TOO_MANY_CONNECTIONS = 4004
    SUBSCRIPTION_LIMIT = 4005
    PROTOCOL_ERROR = 4006


class ProtocolError(Exception):
    def __init__(self, message: str, code: int = CloseCode.PROTOCOL_ERROR) -> None:
        super().__init__(message)
        self.code = code


# ===========================================================================
# Sequencing and replay
# ===========================================================================


@dataclass
class SequencedMessage:
    sequence: int
    channel: str
    payload: dict
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def frame(self) -> dict:
        return {
            "type": ServerMessage.DATA.value, "seq": self.sequence,
            "channel": self.channel, "data": self.payload,
            "ts": self.at.isoformat(),
        }


class ReplayBuffer:
    """A bounded window of recent messages per channel.

    Deliberately small and honest: five minutes of history, and a client asking
    for older than that is told the gap cannot be filled rather than being
    handed a partial replay it would mistake for a complete one.
    """

    def __init__(self, size: int = REPLAY_BUFFER_SIZE,
                 max_age: timedelta = MAX_REPLAY_AGE) -> None:
        self._messages: deque[SequencedMessage] = deque(maxlen=size)
        self.max_age = max_age
        self._sequence = 0

    @property
    def latest_sequence(self) -> int:
        return self._sequence

    def append(self, channel: str, payload: dict) -> SequencedMessage:
        self._sequence += 1
        message = SequencedMessage(self._sequence, channel, payload)
        self._messages.append(message)
        return message

    def since(self, sequence: int, channels: set[str],
              now: datetime | None = None) -> tuple[list[SequencedMessage], str | None]:
        """Messages after `sequence`, plus a reason if the gap cannot be filled."""
        now = now or datetime.now(timezone.utc)

        if sequence >= self._sequence:
            return [], None                      # already current

        fresh = [m for m in self._messages if now - m.at <= self.max_age]
        if not fresh:
            return [], "replay buffer is empty"

        oldest = min(m.sequence for m in fresh)
        if sequence + 1 < oldest:
            # The honest answer: we cannot fill this. The client must resync.
            return [], (
                f"missed messages {sequence + 1}..{oldest - 1} are older than the "
                f"{self.max_age.total_seconds():.0f}s replay window - resynchronise "
                "from a full snapshot"
            )

        return [m for m in fresh if m.sequence > sequence and m.channel in channels], None


# ===========================================================================
# Connection state
# ===========================================================================


@dataclass
class Connection:
    id: str
    user_id: str | None = None
    authenticated: bool = False
    subscriptions: set[str] = field(default_factory=set)
    channels: set[str] = field(default_factory=set)
    connected_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    opened_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    last_ping_sent: float = 0.0
    last_sequence: int = 0
    messages_sent: int = 0
    messages_dropped: int = 0

    @property
    def age(self) -> timedelta:
        return datetime.now(timezone.utc) - self.connected_at

    def stale(self, now: float | None = None,
              timeout: float = HEARTBEAT_TIMEOUT) -> bool:
        """A half-open connection looks perfectly healthy until you ask it."""
        return (now or time.monotonic()) - self.last_seen > timeout

    def needs_ping(self, now: float | None = None,
                   interval: float = HEARTBEAT_INTERVAL) -> bool:
        now = now or time.monotonic()
        return now - max(self.last_ping_sent, self.last_seen) >= interval

    def to_dict(self) -> dict:
        return {
            "id": self.id, "user_id": self.user_id,
            "authenticated": self.authenticated,
            "subscriptions": sorted(self.subscriptions),
            "channels": sorted(self.channels),
            "age_seconds": round(self.age.total_seconds(), 1),
            "last_sequence": self.last_sequence,
            "messages_sent": self.messages_sent,
        }


# ===========================================================================
# Protocol handling
# ===========================================================================


def validate_message(raw: str | bytes) -> dict:
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError(
            f"message exceeds {MAX_MESSAGE_BYTES} bytes", CloseCode.MESSAGE_TOO_BIG
        )
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProtocolError(f"malformed JSON: {exc}") from None

    if not isinstance(message, dict):
        raise ProtocolError("a message must be a JSON object")
    if "type" not in message:
        raise ProtocolError("a message must carry a 'type'")
    return message


def welcome_frame(connection_id: str, latest_sequence: int) -> dict:
    return {
        "type": ServerMessage.WELCOME.value,
        "protocol_version": PROTOCOL_VERSION,
        "connection_id": connection_id,
        "seq": latest_sequence,
        "auth_timeout_seconds": AUTH_TIMEOUT_SECONDS,
        "heartbeat_interval_seconds": HEARTBEAT_INTERVAL,
        "max_subscriptions": MAX_SUBSCRIPTIONS,
        "note": "send {type:'auth', token:'<bearer>'} within the auth timeout",
    }


def error_frame(message: str, code: str = "protocol_error",
                fatal: bool = False) -> dict:
    return {"type": ServerMessage.ERROR.value, "code": code,
            "message": message, "fatal": fatal}


class ConnectionRegistry:
    """Per-user connection limits and lookup.

    A cap matters because a reconnect loop in one browser tab otherwise
    accumulates sockets until the gateway runs out of file descriptors — and
    each one is still being fanned out to.
    """

    def __init__(self, max_per_user: int = MAX_CONNECTIONS_PER_USER) -> None:
        self.connections: dict[str, Connection] = {}
        self.max_per_user = max_per_user
        self.rejected = 0

    def open(self, connection_id: str | None = None) -> Connection:
        connection = Connection(id=connection_id or uuid.uuid4().hex[:12])
        self.connections[connection.id] = connection
        return connection

    def authenticate(self, connection_id: str, user_id: str) -> tuple[bool, str | None]:
        connection = self.connections.get(connection_id)
        if connection is None:
            return False, "unknown connection"

        existing = [
            c for c in self.connections.values()
            if c.user_id == user_id and c.id != connection_id
        ]
        if len(existing) >= self.max_per_user:
            self.rejected += 1
            return False, (
                f"{user_id} already has {len(existing)} open connections "
                f"(limit {self.max_per_user})"
            )

        connection.user_id = user_id
        connection.authenticated = True
        connection.last_seen = time.monotonic()
        return True, None

    def close(self, connection_id: str) -> None:
        self.connections.pop(connection_id, None)

    def for_user(self, user_id: str) -> list[Connection]:
        return [c for c in self.connections.values() if c.user_id == user_id]

    def stale(self, now: float | None = None) -> list[Connection]:
        return [c for c in self.connections.values() if c.stale(now)]

    def unauthenticated(self, now: float | None = None) -> list[Connection]:
        """Connections that never authenticated inside the window.

        Measured from when the socket opened, not from last activity: keying
        this off `last_seen` let an anonymous client hold a connection open
        indefinitely just by sending frames, which is exactly the client you
        most want to shed.
        """
        now = now or time.monotonic()
        return [
            c for c in self.connections.values()
            if not c.authenticated and now - c.opened_at > AUTH_TIMEOUT_SECONDS
        ]

    def stats(self) -> dict:
        return {
            "connections": len(self.connections),
            "authenticated": sum(1 for c in self.connections.values() if c.authenticated),
            "rejected": self.rejected,
            "total_subscriptions": sum(
                len(c.subscriptions) for c in self.connections.values()
            ),
        }


def handle_subscribe(connection: Connection, message: dict) -> dict:
    if not connection.authenticated:
        raise ProtocolError("authenticate before subscribing", CloseCode.UNAUTHENTICATED)

    symbols = message.get("symbols", [])
    channels = message.get("channels", ["quotes"])
    if not isinstance(symbols, list) or not isinstance(channels, list):
        raise ProtocolError("'symbols' and 'channels' must be arrays")

    requested = {str(s).upper() for s in symbols}
    if len(requested) > MAX_SUBSCRIPTIONS:
        raise ProtocolError(
            f"{len(requested)} symbols requested, limit is {MAX_SUBSCRIPTIONS}",
            CloseCode.SUBSCRIPTION_LIMIT,
        )

    connection.subscriptions = requested
    connection.channels = {str(c) for c in channels}

    return {
        "type": ServerMessage.SUBSCRIBED.value,
        "symbols": sorted(connection.subscriptions),
        "channels": sorted(connection.channels),
    }


def handle_unsubscribe(connection: Connection, message: dict) -> dict:
    symbols = {str(s).upper() for s in message.get("symbols", [])}
    if symbols:
        connection.subscriptions -= symbols
    else:
        connection.subscriptions.clear()
    return {
        "type": ServerMessage.UNSUBSCRIBED.value,
        "symbols": sorted(connection.subscriptions),
    }


def handle_resume(connection: Connection, message: dict,
                  buffer: ReplayBuffer) -> tuple[dict, list[dict]]:
    """Fill the gap since the client's last sequence, or say why we cannot."""
    if not connection.authenticated:
        raise ProtocolError("authenticate before resuming", CloseCode.UNAUTHENTICATED)

    try:
        last_seen = int(message.get("seq", 0))
    except (TypeError, ValueError):
        raise ProtocolError("'seq' must be an integer") from None

    missed, problem = buffer.since(last_seen, connection.channels or {"quotes"})

    if problem:
        return {
            "type": ServerMessage.GAP.value, "from_seq": last_seen,
            "current_seq": buffer.latest_sequence, "reason": problem,
            "action": "request a full snapshot over REST before resuming the stream",
        }, []

    connection.last_sequence = buffer.latest_sequence
    return {
        "type": ServerMessage.RESUMED.value, "from_seq": last_seen,
        "current_seq": buffer.latest_sequence, "replayed": len(missed),
    }, [m.frame() for m in missed]


# ===========================================================================
# Backpressure
# ===========================================================================


@dataclass
class BackpressurePolicy:
    """A slow consumer must not become the server's problem.

    Quotes are droppable — the next tick supersedes the last. Alerts are not:
    dropping a stop-loss notification to protect a buffer would defeat the
    entire point of the channel, so a client too slow for those is disconnected
    instead.
    """

    max_queue: int = 256
    droppable_channels: frozenset[str] = frozenset({"quotes", "agent.progress"})

    def decide(self, channel: str, queue_depth: int) -> tuple[str, str | None]:
        if queue_depth < self.max_queue:
            return "send", None
        if channel in self.droppable_channels:
            return "drop", f"{channel} is coalescable - the next update supersedes it"
        return "disconnect", (
            f"client is {queue_depth} messages behind on '{channel}', which cannot "
            "be dropped safely"
        )

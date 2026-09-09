"""The live WebSocket endpoint (GAPS §11 WebSocket, wiring).

`ws_protocol.py` defined authentication, heartbeat, sequencing and replay, and
the running endpoint used none of it — it accepted anonymous connections and
streamed the same portfolio data the REST API guards behind a bearer token.

This is the hub that actually runs. Every frame goes through the sequenced
buffer, so a client that reconnects can ask for exactly what it missed and be
told honestly when the gap is too old to fill.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from fastapi import WebSocket, WebSocketDisconnect

from alphadesk.api.ws_protocol import (
    HEARTBEAT_INTERVAL, BackpressurePolicy, ClientMessage,
    CloseCode, Connection, ConnectionRegistry, ProtocolError, ReplayBuffer,
    ServerMessage, error_frame, handle_resume, handle_subscribe, handle_unsubscribe,
    validate_message, welcome_frame,
)

log = logging.getLogger(__name__)

# A client that is told only "protocol_error" cannot tell "log in again" from
# "your payload is malformed", and will usually retry the wrong one.
_ERROR_CODES = {
    CloseCode.UNAUTHENTICATED: "unauthenticated",
    CloseCode.AUTH_TIMEOUT: "auth_timeout",
    CloseCode.TOO_MANY_CONNECTIONS: "too_many_connections",
    CloseCode.POLICY_VIOLATION: "policy_violation",
    CloseCode.PROTOCOL_ERROR: "protocol_error",
}


class Hub:
    """Authenticated, sequenced, subscription-scoped fan-out."""

    def __init__(self, auth_service=None) -> None:
        self.registry = ConnectionRegistry()
        self.buffer = ReplayBuffer()
        self.policy = BackpressurePolicy()
        self.auth_service = auth_service
        self.sockets: dict[str, WebSocket] = {}
        self.dropped = 0
        self.disconnected_slow = 0

    # ------------------------------------------------------------------ send

    async def _send(self, connection_id: str, frame: dict) -> bool:
        socket = self.sockets.get(connection_id)
        if socket is None:
            return False
        try:
            await socket.send_json(frame)
            return True
        except Exception:
            await self.disconnect(connection_id)
            return False

    async def broadcast(
        self, channel: str, payload: dict, user_id: str | None = None
    ) -> int:
        """Fan out one update, sequenced so a gap is detectable.

        Quotes are filtered per subscription. `user_id` addresses a frame to one
        person: a position alert names the symbol and the size of the loss, so
        sending it to every connected client leaks the holding behind it.
        """
        # An addressed frame is not put in the shared replay buffer - anyone
        # resuming from a sequence number could then read it.
        if user_id is not None:
            return await self._deliver_to_user(channel, payload, user_id)

        message = self.buffer.append(channel, payload)
        delivered = 0

        for connection in list(self.registry.connections.values()):
            if not connection.authenticated:
                continue
            if connection.channels and channel not in connection.channels:
                continue

            if channel == "quotes":
                scoped = {s: v for s, v in payload.items() if s in connection.subscriptions}
                if not scoped:
                    continue
                frame = {**message.frame(), "data": scoped}
            else:
                frame = message.frame()

            socket = self.sockets.get(connection.id)
            queue_depth = getattr(socket, "_queue_depth", 0) if socket else 0
            action, reason = self.policy.decide(channel, queue_depth)

            if action == "drop":
                connection.messages_dropped += 1
                self.dropped += 1
                continue
            if action == "disconnect":
                log.warning("disconnecting slow client %s: %s", connection.id, reason)
                self.disconnected_slow += 1
                await self.disconnect(connection.id, CloseCode.POLICY_VIOLATION)
                continue

            if await self._send(connection.id, frame):
                connection.last_sequence = message.sequence
                connection.messages_sent += 1
                delivered += 1

        return delivered

    async def _deliver_to_user(self, channel: str, payload: dict, user_id: str) -> int:
        """One recipient, every device they have open."""
        delivered = 0
        frame = {"type": "event", "channel": channel, "seq": None, "data": payload}

        for connection in list(self.registry.connections.values()):
            if not connection.authenticated or connection.user_id != user_id:
                continue
            if connection.channels and channel not in connection.channels:
                continue
            if await self._send(connection.id, frame):
                connection.messages_sent += 1
                delivered += 1
        return delivered

    async def disconnect(self, connection_id: str, code: int = CloseCode.NORMAL) -> None:
        socket = self.sockets.pop(connection_id, None)
        self.registry.close(connection_id)
        if socket is not None:
            with contextlib.suppress(Exception):
                await socket.close(code=code)

    # ------------------------------------------------------------------ loop

    async def heartbeat_loop(self) -> None:
        """Ping idle clients and reap the ones that stopped answering.

        A half-open connection looks perfectly healthy until you ask it, and the
        server keeps fanning out to a socket nobody is reading.
        """
        try:
            while True:
                await asyncio.sleep(HEARTBEAT_INTERVAL / 2)
                now = time.monotonic()

                for connection in self.registry.stale(now):
                    log.info("reaping stale connection %s", connection.id)
                    await self.disconnect(connection.id, CloseCode.HEARTBEAT_TIMEOUT)

                for connection in self.registry.unauthenticated(now):
                    log.info("closing unauthenticated connection %s", connection.id)
                    await self.disconnect(connection.id, CloseCode.AUTH_TIMEOUT)

                for connection in list(self.registry.connections.values()):
                    if connection.authenticated and connection.needs_ping(now):
                        connection.last_ping_sent = now
                        await self._send(connection.id, {
                            "type": ServerMessage.PING.value,
                            "seq": self.buffer.latest_sequence,
                        })
        except asyncio.CancelledError:
            raise

    def stats(self) -> dict:
        return {
            **self.registry.stats(),
            "latest_sequence": self.buffer.latest_sequence,
            "dropped_frames": self.dropped,
            "disconnected_slow": self.disconnected_slow,
        }

    # ------------------------------------------------------------------ session

    async def serve(self, socket: WebSocket) -> None:
        await socket.accept()
        connection = self.registry.open()
        self.sockets[connection.id] = socket

        await socket.send_json(welcome_frame(connection.id, self.buffer.latest_sequence))

        try:
            while True:
                raw = await socket.receive_text()
                connection.last_seen = time.monotonic()

                try:
                    message = validate_message(raw)
                    await self._handle(connection, message)
                except ProtocolError as exc:
                    fatal = exc.code != CloseCode.PROTOCOL_ERROR
                    await socket.send_json(
                        error_frame(str(exc), code=_ERROR_CODES.get(
                            exc.code, "protocol_error"), fatal=fatal)
                    )
                    if fatal:
                        await self.disconnect(connection.id, exc.code)
                        return

        except WebSocketDisconnect:
            pass
        except Exception as exc:
            log.info("websocket %s ended: %s", connection.id, exc)
        finally:
            await self.disconnect(connection.id)

    async def _handle(self, connection: Connection, message: dict) -> None:
        kind = message.get("type")

        if kind == ClientMessage.AUTH.value:
            await self._authenticate(connection, message)
            return

        if kind == ClientMessage.PONG.value:
            return                          # last_seen already refreshed

        if not connection.authenticated:
            raise ProtocolError(
                "authenticate before sending anything else", CloseCode.UNAUTHENTICATED
            )

        if kind == ClientMessage.SUBSCRIBE.value:
            await self._send(connection.id, handle_subscribe(connection, message))
        elif kind == ClientMessage.UNSUBSCRIBE.value:
            await self._send(connection.id, handle_unsubscribe(connection, message))
        elif kind == ClientMessage.RESUME.value:
            frame, replayed = handle_resume(connection, message, self.buffer)
            await self._send(connection.id, frame)
            for missed in replayed:
                await self._send(connection.id, missed)
        else:
            raise ProtocolError(f"unknown message type {kind!r}")

    async def _authenticate(self, connection: Connection, message: dict) -> None:
        token = message.get("token", "")
        if not token or self.auth_service is None:
            await self._send(connection.id, error_frame(
                "authentication required", code="unauthenticated", fatal=True
            ))
            await self.disconnect(connection.id, CloseCode.UNAUTHENTICATED)
            return

        from alphadesk.security.auth import AuthError

        try:
            user = self.auth_service.current_user(token)
        except AuthError as exc:
            await self._send(connection.id, error_frame(
                f"authentication failed: {exc}", code="unauthenticated", fatal=True
            ))
            await self.disconnect(connection.id, CloseCode.UNAUTHENTICATED)
            return

        ok, reason = self.registry.authenticate(connection.id, user.id)
        if not ok:
            await self._send(connection.id, error_frame(
                reason or "connection refused", code="too_many_connections", fatal=True
            ))
            await self.disconnect(connection.id, CloseCode.TOO_MANY_CONNECTIONS)
            return

        await self._send(connection.id, {
            "type": ServerMessage.AUTHENTICATED.value,
            "user_id": user.id,
            "seq": self.buffer.latest_sequence,
            "heartbeat_interval_seconds": HEARTBEAT_INTERVAL,
        })

"""Trigger engine + dedup/throttle (spec 5.7, ALG-13).

Deterministic and on the hot path: a stop-loss breach fires in milliseconds and
never waits on a model. Two properties matter most and are implemented here:

  * fires on STATE TRANSITIONS, not per tick (FR-927) — HOLD->TRIM notifies,
    TRIM->TRIM does not
  * suppressions are recorded with a reason, never dropped silently
"""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from alphadesk.domain.types import Notification, PositionHealth, Recommendation, Verdict

SEVERITY_OF = {
    "stop_hit": "CRITICAL",
    "risk_breach": "CRITICAL",
    "target_hit": "HIGH",
    "verdict_change": "HIGH",
    "thesis_break": "HIGH",
    "surveillance": "HIGH",
    "new_picks": "MEDIUM",
    "regime_flip": "MEDIUM",
    "system": "MEDIUM",
}

COOLDOWN = timedelta(minutes=15)
MAX_PER_HOUR = 20


class TriggerEngine:
    def __init__(self) -> None:
        self._state: dict[str, str] = {}                    # dedup_key -> state_hash
        self._last_sent: dict[str, datetime] = {}
        # (dedup_key, state_hash) -> when that exact state last fired.
        # Keyed on the state, so escalation is never muted - only flapping is.
        self._last_fired_state: dict[tuple[str, str], datetime] = {}
        self._recent: deque[datetime] = deque(maxlen=200)
        self.suppressed: list[dict] = []
        self.notifications: list[Notification] = []

    # ------------------------------------------------------------------ gates

    @staticmethod
    def _key(symbol: str | None, trigger: str, user_id: str | None = None) -> str:
        """Dedup is per recipient, not per symbol.

        Keyed on the symbol alone, the first user to breach a stop in RELIANCE
        suppresses that alert for everyone else holding it - the people who most
        needed to hear it.
        """
        return hashlib.sha1(
            f"{user_id or '*'}|{symbol}|{trigger}".encode(), usedforsecurity=False
        ).hexdigest()[:16]

    def _allow(self, key: str, state_hash: str, severity: str) -> tuple[bool, str | None]:
        # 1. Transition guard: the same state must never re-notify (FR-927).
        if self._state.get(key) == state_hash:
            return False, "no state transition"

        now = datetime.now(timezone.utc)

        if severity != "CRITICAL":
            # 2. Oscillation guard. The cooldown exists to stop a value flapping
            #    between two states (TRIM->HOLD->TRIM), NOT to mute escalation.
            #    Keying it on the state itself means HOLD->TRIM->EXIT always
            #    notifies, while TRIM->HOLD->TRIM inside the window does not.
            last_same = self._last_fired_state.get((key, state_hash))
            if last_same and now - last_same < COOLDOWN:
                return False, "state repeated within cooldown window"

            # 3. Hourly cap, with surplus collapsed into a digest.
            while self._recent and now - self._recent[0] > timedelta(hours=1):
                self._recent.popleft()
            if len(self._recent) >= MAX_PER_HOUR:
                return False, "hourly rate limit - collapsed into digest"

        return True, None

    def _emit(
        self, symbol: str | None, trigger: str, title: str, body: str, payload: dict,
        state_hash: str, user_id: str | None = None,
    ) -> Notification | None:
        severity = SEVERITY_OF.get(trigger, "LOW")
        key = self._key(symbol, trigger, user_id)
        allowed, reason = self._allow(key, state_hash, severity)

        self._state[key] = state_hash
        if not allowed:
            self.suppressed.append(
                {"symbol": symbol, "trigger": trigger, "reason": reason,
                 "user_id": user_id, "at": datetime.now(timezone.utc)}
            )
            return None

        now = datetime.now(timezone.utc)
        self._last_sent[key] = now
        self._last_fired_state[(key, state_hash)] = now
        self._recent.append(now)
        note = Notification(
            id=str(uuid.uuid4()), user_id=user_id, symbol=symbol, trigger_type=trigger,
            severity=severity, title=title, body=body, payload=payload, created_at=now,
        )
        self.notifications.append(note)
        return note

    # ------------------------------------------------------------------ triggers

    def evaluate_positions(self, healths: list[PositionHealth]) -> list[Notification]:
        out: list[Notification] = []
        for h in healths:
            if h.verdict is Verdict.EXIT and "stop-loss breached" in h.reason:
                n = self._emit(
                    h.symbol, "stop_hit",
                    f"{h.symbol}: stop-loss breached",
                    f"{h.reason}. Position is {h.pnl_pct:+.2f}% "
                    f"({h.net_pnl_after_costs:+,.0f} after costs).",
                    {"ltp": h.ltp, "health": h.health_score, "verdict": h.verdict.value},
                    state_hash=f"stop:{h.verdict.value}",
                    user_id=h.user_id,
                )
            elif "target reached" in h.reason:
                n = self._emit(
                    h.symbol, "target_hit",
                    f"{h.symbol}: target reached",
                    f"{h.reason}. Up {h.pnl_pct:+.2f}%.",
                    {"ltp": h.ltp, "health": h.health_score},
                    state_hash=f"target:{h.verdict.value}",
                    user_id=h.user_id,
                )
            else:
                n = self._emit(
                    h.symbol, "verdict_change",
                    f"{h.symbol}: {h.verdict.value}",
                    f"{h.reason}. Health {h.health_score:.0f}/100, P&L {h.pnl_pct:+.2f}%.",
                    {"ltp": h.ltp, "health": h.health_score, "verdict": h.verdict.value},
                    state_hash=f"verdict:{h.verdict.value}",
                    user_id=h.user_id,
                )
            if n:
                out.append(n)
        return out

    def evaluate_picks(self, picks: list[Recommendation]) -> list[Notification]:
        if not picks:
            return []
        symbols = ",".join(p.symbol for p in picks[:10])
        n = self._emit(
            None, "new_picks",
            f"New Top {len(picks)} published",
            f"Highest conviction: {picks[0].symbol} at {picks[0].conviction:.0f}/100. "
            f"List: {symbols}",
            {"symbols": [p.symbol for p in picks]},
            state_hash=hashlib.sha1(symbols.encode(), usedforsecurity=False).hexdigest()[:12],
        )
        return [n] if n else []

    def evaluate_regime(self, regime: str) -> list[Notification]:
        n = self._emit(
            None, "regime_flip",
            f"Market regime: {regime}",
            f"The classifier has moved the market to {regime}. "
            "Analyst weights and screen strictness adjust automatically.",
            {"regime": regime},
            state_hash=f"regime:{regime}",
        )
        return [n] if n else []

    def evaluate_portfolio_risk(self, warnings: list[str]) -> list[Notification]:
        if not warnings:
            return []
        n = self._emit(
            None, "risk_breach",
            "Portfolio risk limit breached",
            " | ".join(warnings[:3]),
            {"warnings": warnings},
            state_hash=hashlib.sha1("".join(warnings).encode(), usedforsecurity=False).hexdigest()[:12],
        )
        return [n] if n else []

    # ------------------------------------------------------------------ read

    def unread(self, limit: int = 50) -> list[Notification]:
        return sorted(
            [n for n in self.notifications if not n.read],
            key=lambda n: n.created_at, reverse=True,
        )[:limit]

    def mark_read(self, note_id: str) -> bool:
        for n in self.notifications:
            if n.id == note_id:
                n.read = True
                return True
        return False

    def stats(self) -> dict:
        by_sev: dict[str, int] = defaultdict(int)
        for n in self.notifications:
            by_sev[n.severity] += 1
        return {
            "total": len(self.notifications),
            "unread": sum(1 for n in self.notifications if not n.read),
            "suppressed": len(self.suppressed),
            "by_severity": dict(by_sev),
        }


engine = TriggerEngine()

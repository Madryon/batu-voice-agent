"""3-State Machine (SLEEP -> COMMAND -> DICTATION + AWAITING_CONFIRM + MUTED)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Optional


class AgentState(str, Enum):
    """Runtime states matching status orb colors."""
    SLEEP = "SLEEP"
    COMMAND = "COMMAND"
    DICTATION = "DICTATION"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    MUTED = "MUTED"


@dataclass(frozen=True)
class PendingConfirmation:
    """Queued Tier-3 destructive tool waiting for explicit spoken 'confirm'."""
    tool: str
    args: Mapping[str, Any]
    prompt: str
    expires_at: float
    previous_state: AgentState


StateChangeCallback = Callable[[AgentState, AgentState], None]


class StateMachine:
    """Thread-safe deterministic agent state controller with idle & confirm expiry."""

    def __init__(
        self,
        command_idle_timeout_s: float = 15.0,
        confirm_timeout_s: float = 5.0,
        initial_state: AgentState = AgentState.SLEEP,
        time_fn: Callable[[], float] = time.monotonic,
        on_change: Optional[StateChangeCallback] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.command_idle_timeout_s = max(1.0, float(command_idle_timeout_s))
        self.confirm_timeout_s = max(1.0, float(confirm_timeout_s))
        self._time = time_fn
        self._state = initial_state
        self._unmute_state = initial_state if initial_state != AgentState.MUTED else AgentState.SLEEP
        self._last_activity = self._time()
        self._pending: Optional[PendingConfirmation] = None
        self._on_change = on_change

    def _emit_change(self, prev: AgentState, curr: AgentState) -> None:
        if prev != curr and self._on_change is not None:
            self._on_change(prev, curr)

    @property
    def state(self) -> AgentState:
        """Current state after enforcing timeout transitions cleanly."""
        self.check_timeouts()
        with self._lock:
            return self._state

    @property
    def pending_confirmation(self) -> Optional[PendingConfirmation]:
        """Return active pending confirmation if unexpired, else None."""
        self.check_timeouts()
        with self._lock:
            return self._pending

    def check_timeouts(self) -> AgentState:
        """Expire pending confirmation (5s) or COMMAND inactivity (15s) cleanly."""
        cb_pair: Optional[tuple[AgentState, AgentState]] = None
        with self._lock:
            now = self._time()
            if self._state == AgentState.AWAITING_CONFIRM and self._pending is not None:
                if now > self._pending.expires_at:
                    prev = self._state
                    restore = self._pending.previous_state
                    self._pending = None
                    if restore == AgentState.COMMAND and (now - self._last_activity) > self.command_idle_timeout_s:
                        restore = AgentState.SLEEP
                    self._state = restore
                    cb_pair = (prev, self._state)
            elif self._state == AgentState.COMMAND:
                if (now - self._last_activity) > self.command_idle_timeout_s:
                    prev = self._state
                    self._state = AgentState.SLEEP
                    cb_pair = (prev, self._state)
            curr = self._state
        if cb_pair is not None:
            self._emit_change(*cb_pair)
        return curr

    def touch_activity(self) -> None:
        """Reset inactivity clock on recognized user command."""
        with self._lock:
            self._last_activity = self._time()

    def _set_state(self, new_state: AgentState) -> AgentState:
        with self._lock:
            prev = self._state
            self._state = new_state
            self._last_activity = self._time()
            if new_state != AgentState.AWAITING_CONFIRM:
                self._pending = None
        self._emit_change(prev, new_state)
        return new_state

    def wake(self) -> AgentState:
        """Transition SLEEP -> COMMAND cleanly (preserves DICTATION if already dictating)."""
        with self._lock:
            if self._state == AgentState.MUTED:
                return self._state
            if self._state == AgentState.DICTATION:
                self._last_activity = self._time()
                return self._state
            return self._set_state(AgentState.COMMAND)

    def sleep(self) -> AgentState:
        """Return to low-power SLEEP mode."""
        with self._lock:
            if self._state == AgentState.MUTED:
                self._unmute_state = AgentState.SLEEP
                return self._state
            return self._set_state(AgentState.SLEEP)

    def enter_dictation(self) -> AgentState:
        """Switch into continuous DICTATION mode."""
        with self._lock:
            if self._state == AgentState.MUTED:
                return self._state
            return self._set_state(AgentState.DICTATION)

    def exit_dictation(self) -> AgentState:
        """Return from DICTATION to COMMAND mode."""
        with self._lock:
            if self._state == AgentState.MUTED:
                return self._state
            return self._set_state(AgentState.COMMAND)

    def set_muted(self, muted: bool) -> AgentState:
        """Explicitly mute or unmute voice handling."""
        cb_pair: Optional[tuple[AgentState, AgentState]] = None
        with self._lock:
            prev = self._state
            if muted and prev != AgentState.MUTED:
                self._unmute_state = (
                    AgentState.COMMAND if prev == AgentState.AWAITING_CONFIRM else prev
                )
                self._pending = None
                self._state = AgentState.MUTED
                cb_pair = (prev, self._state)
            elif not muted and prev == AgentState.MUTED:
                self._state = self._unmute_state
                self._last_activity = self._time()
                cb_pair = (prev, self._state)
            curr = self._state
        if cb_pair is not None:
            self._emit_change(*cb_pair)
        return curr

    def toggle_mute(self) -> AgentState:
        """Flip MUTED state."""
        return self.set_muted(self.state != AgentState.MUTED)

    def request_confirmation(self, tool: str, args: Mapping[str, Any], prompt: str) -> PendingConfirmation:
        """Enter AWAITING_CONFIRM with a bounded TTL for Tier-3 destructive tools."""
        with self._lock:
            prev = self._state
            restore = AgentState.COMMAND if prev in (AgentState.SLEEP, AgentState.AWAITING_CONFIRM) else prev
            pending = PendingConfirmation(
                tool=tool,
                args=dict(args),
                prompt=prompt,
                expires_at=self._time() + self.confirm_timeout_s,
                previous_state=restore,
            )
            self._pending = pending
            self._state = AgentState.AWAITING_CONFIRM
            self._last_activity = self._time()
        self._emit_change(prev, AgentState.AWAITING_CONFIRM)
        return pending

    def resolve_confirmation(self, confirmed: bool) -> Optional[PendingConfirmation]:
        """Consume pending confirmation if active; return PendingConfirmation iff confirmed=True."""
        self.check_timeouts()
        cb_pair: Optional[tuple[AgentState, AgentState]] = None
        chosen: Optional[PendingConfirmation] = None
        with self._lock:
            if self._state != AgentState.AWAITING_CONFIRM or self._pending is None:
                return None
            pending = self._pending
            self._pending = None
            prev = self._state
            self._state = pending.previous_state
            self._last_activity = self._time()
            cb_pair = (prev, self._state)
            if confirmed:
                chosen = pending
        if cb_pair is not None:
            self._emit_change(*cb_pair)
        return chosen

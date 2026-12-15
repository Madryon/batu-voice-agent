"""OpenJarvis-style Pluggable Tool Registry with mandatory 3-Tier Safety Gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Mapping, Optional

from .event_bus import EventBus
from .memory import MemoryStore
from .state_machine import AgentState, StateMachine


class RiskTier(IntEnum):
    """Execution risk classification enforced on every tool."""
    SAFE = 1            # Execute immediately
    STATE_CHANGING = 2  # Execute + audit log + undo hint
    DESTRUCTIVE = 3     # Gate in AWAITING_CONFIRM until explicit spoken "confirm"


@dataclass(frozen=True)
class ToolResult:
    """Standardized tool response."""
    ok: bool
    message: str
    undo_hint: str = ""
    mode_delta: Optional[AgentState] = None
    data: Any = None


ToolHandler = Callable[[dict[str, Any]], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    """Registered skill/tool metadata + handler."""
    name: str
    description: str
    risk_tier: RiskTier
    handler: ToolHandler
    confirm_prompt: str = ""
    arg_keys: tuple[str, ...] = field(default_factory=tuple)


class ToolRegistry:
    """Central registry enforcing RiskTier safety rules and audit logging."""

    def __init__(
        self,
        memory: Optional[MemoryStore] = None,
        bus: Optional[EventBus] = None,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._memory = memory
        self._bus = bus

    def register(
        self,
        name: str,
        description: str,
        risk_tier: RiskTier,
        handler: ToolHandler,
        confirm_prompt: str = "",
        arg_keys: tuple[str, ...] = (),
    ) -> ToolSpec:
        spec = ToolSpec(
            name=name,
            description=description,
            risk_tier=RiskTier(risk_tier),
            handler=handler,
            confirm_prompt=confirm_prompt,
            arg_keys=arg_keys,
        )
        self._tools[name] = spec
        return spec

    def tool(
        self,
        name: str,
        description: str,
        risk_tier: RiskTier,
        confirm_prompt: str = "",
        arg_keys: tuple[str, ...] = (),
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator registering a function directly into the ToolRegistry."""
        def _deco(fn: ToolHandler) -> ToolHandler:
            self.register(name, description, risk_tier, fn, confirm_prompt=confirm_prompt, arg_keys=arg_keys)
            return fn
        return _deco

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return sorted(self._tools.values(), key=lambda t: (int(t.risk_tier), t.name))

    def execute_or_gate(
        self,
        name: str,
        args: Optional[Mapping[str, Any]],
        state_machine: StateMachine,
        confirmed: bool = False,
    ) -> ToolResult:
        """Validate, gate Tier-3 destructive tools, execute handler safely, and audit log."""
        state_machine.check_timeouts()
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(ok=False, message=f"Unknown tool '{name}'.")
        payload = dict(args or {})

        if spec.risk_tier == RiskTier.DESTRUCTIVE and not confirmed:
            prompt = spec.confirm_prompt.format(**payload) if (spec.confirm_prompt and payload) else (
                spec.confirm_prompt or f"Confirm {spec.description.lower()}? Say 'confirm' or 'cancel'."
            )
            state_machine.request_confirmation(name, payload, prompt)
            if self._bus is not None:
                self._bus.publish("safety.awaiting_confirm", {"tool": name, "args": payload, "prompt": prompt})
            return ToolResult(ok=False, message=prompt, mode_delta=AgentState.AWAITING_CONFIRM)

        try:
            res = spec.handler(payload)
        except Exception as exc:
            res = ToolResult(ok=False, message=f"{name} failed: {exc}")

        if res.ok:
            state_machine.touch_activity()
        if self._memory is not None:
            self._memory.log_action(name, spec.risk_tier.name, payload, res.ok, res.message)
        if self._bus is not None:
            self._bus.publish("tool.executed", {"tool": name, "risk": spec.risk_tier.name, "ok": res.ok, "message": res.message})
        return res

    def confirm_pending(self, state_machine: StateMachine) -> ToolResult:
        """Execute active Tier-3 action if user said 'confirm' within timeout window."""
        pending = state_machine.resolve_confirmation(confirmed=True)
        if pending is None:
            return ToolResult(ok=False, message="Nothing pending confirmation (or confirmation timed out).")
        return self.execute_or_gate(pending.tool, pending.args, state_machine, confirmed=True)

    def cancel_pending(self, state_machine: StateMachine) -> ToolResult:
        """Abort active Tier-3 action if user said 'cancel'."""
        had = state_machine.pending_confirmation is not None
        state_machine.resolve_confirmation(confirmed=False)
        return ToolResult(ok=True, message="Cancelled." if had else "Nothing to cancel.")

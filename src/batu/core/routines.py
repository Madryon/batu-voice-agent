"""Validated reusable Voice Routines adapted from audited Freefall (tasks/routines.py, MIT).

Refuses to store API keys/secrets, pipe-to-shell commands, or irreversible destructive
actions inside reusable macros, while persisting safe command sequences in SQLite.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .memory import MemoryStore
from .redact import redact
from .safety_gate import RISKY_EN_RE, RISKY_HI_PLAIN_RE, SafetyGate

MAX_ROUTINE_STEPS = 20
_DESTRUCTIVE_MACRO_RE = re.compile(
    r"\b(?:shut\s*down|shutdown|turn\s+off(?:\s+the)?\s+pc|restart\s+pc|reboot|run\s+command)\b",
    re.I,
)


class RoutineValidationError(ValueError):
    """Raised when a routine fails secret, length, or safety validation."""


def _is_clean_text(value: str, max_len: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value.strip()) <= max_len
        and value.isprintable()
        and redact(value) == value
    )


@dataclass(frozen=True)
class VoiceRoutine:
    """Validated named multi-step voice workflow."""

    name: str
    commands: tuple[str, ...]

    @classmethod
    def validate(cls, name: str, raw_commands: Sequence[str], gate: Optional[SafetyGate] = None) -> "VoiceRoutine":
        clean_name = " ".join((name or "").strip().lower().split())
        if not _is_clean_text(clean_name, 48):
            raise RoutineValidationError("Routine name must be 1-48 printable chars with no secrets.")
        if RISKY_EN_RE.search(clean_name) or RISKY_HI_PLAIN_RE.search(clean_name):
            raise RoutineValidationError("Routine name cannot look like a risky credential/payment action.")

        steps = [str(s).strip() for s in raw_commands if str(s).strip()]
        if not (1 <= len(steps) <= MAX_ROUTINE_STEPS):
            raise RoutineValidationError(f"Routine needs 1-{MAX_ROUTINE_STEPS} non-empty command steps.")

        chk_gate = gate or SafetyGate()
        for step in steps:
            if not _is_clean_text(step, 256):
                raise RoutineValidationError("Routine step rejected: contains secrets or invalid characters.")
            if _DESTRUCTIVE_MACRO_RE.search(step):
                raise RoutineValidationError(f"Destructive step '{step}' cannot be saved inside a routine.")
            verdict = chk_gate.check_shell_command(step)
            if verdict.denied:
                raise RoutineValidationError(f"Routine step blocked by safety gate: {verdict.reason}")

        return cls(name=clean_name, commands=tuple(steps))

    def to_payload(self) -> dict[str, Any]:
        return {"name": self.name, "commands": list(self.commands)}

    @classmethod
    def from_payload(cls, data: Any, gate: Optional[SafetyGate] = None) -> "VoiceRoutine":
        if not isinstance(data, dict):
            raise RoutineValidationError("Routine payload must be a JSON object.")
        cmds = data.get("commands")
        if not isinstance(cmds, list):
            raise RoutineValidationError("Routine payload requires a commands list.")
        return cls.validate(str(data.get("name", "")), [str(x) for x in cmds], gate=gate)


class RoutineManager:
    """Persists and retrieves validated VoiceRoutines from SQLite or in-memory dict."""

    def __init__(self, memory: Optional[MemoryStore] = None, safety_gate: Optional[SafetyGate] = None) -> None:
        self._memory = memory
        self._gate = safety_gate or SafetyGate()
        self._local: dict[str, VoiceRoutine] = {}

    def save(self, name: str, raw_commands: Sequence[str] | str) -> VoiceRoutine:
        if isinstance(raw_commands, str):
            parts = [p.strip() for p in re.split(r"\s+\band\s+then\b\s+|;", raw_commands, flags=re.I) if p.strip()]
        else:
            parts = list(raw_commands)
        routine = VoiceRoutine.validate(name, parts, gate=self._gate)
        if self._memory is not None:
            self._memory.save_routine(routine.name, routine.commands)
        self._local[routine.name] = routine
        return routine

    def get(self, name: str) -> Optional[VoiceRoutine]:
        key = " ".join((name or "").strip().lower().split())
        if not key:
            return None
        if self._memory is not None:
            steps = self._memory.get_routine(key)
            if steps is not None:
                try:
                    return VoiceRoutine.validate(key, steps, gate=self._gate)
                except RoutineValidationError:
                    return None
        return self._local.get(key)

    def list_names(self) -> list[str]:
        if self._memory is not None:
            return sorted(self._memory.list_routines().keys())
        return sorted(self._local.keys())

    def delete(self, name: str) -> bool:
        key = " ".join((name or "").strip().lower().split())
        removed = key in self._local
        self._local.pop(key, None)
        if self._memory is not None:
            removed = self._memory.delete_routine(key) or removed
        return removed

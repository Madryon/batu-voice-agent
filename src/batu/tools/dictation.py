"""Dictation typing via clipboard paste (Ctrl+V + restore) and inline voice edits."""
from __future__ import annotations

import os
import platform
import subprocess
import time
from typing import Any, Callable, Optional

from ..core.registry import RiskTier, ToolRegistry, ToolResult


class ClipboardTyper:
    """Instant sentence typing via clipboard Ctrl+V with prior clipboard restoration."""

    def __init__(
        self,
        clipboard_get: Optional[Callable[[], str]] = None,
        clipboard_set: Optional[Callable[[str], None]] = None,
        send_hotkey_fn: Optional[Callable[..., None]] = None,
        restore_delay_s: float = 0.05,
    ) -> None:
        self._clip_get = clipboard_get
        self._clip_set = clipboard_set
        self._hotkey = send_hotkey_fn
        self._delay = float(restore_delay_s)

    def _get_clipboard(self) -> str:
        if self._clip_get is not None:
            return self._clip_get()
        import pyperclip
        return str(pyperclip.paste() or "")

    def _set_clipboard(self, text: str) -> None:
        if self._clip_set is not None:
            self._clip_set(text)
            return
        import pyperclip
        pyperclip.copy(text)

    def _trigger_hotkey(self, *keys: str) -> None:
        if self._hotkey is not None:
            self._hotkey(*keys)
            return
        from pynput.keyboard import Controller, Key
        kb = Controller()
        key_objs = [getattr(Key, k, k) for k in keys]
        for k in key_objs[:-1]:
            kb.press(k)
        kb.press(key_objs[-1])
        kb.release(key_objs[-1])
        for k in reversed(key_objs[:-1]):
            kb.release(k)

    def paste_text(self, text: str) -> bool:
        """Paste text immediately with Ctrl+V and restore previous clipboard content."""
        if not text:
            return False
        prior = ""
        try:
            prior = self._get_clipboard()
        except Exception:
            prior = ""
        try:
            self._set_clipboard(text)
            self._trigger_hotkey("ctrl", "v")
            if self._delay > 0:
                time.sleep(self._delay)
            return True
        finally:
            try:
                self._set_clipboard(prior)
            except Exception:
                pass

    def edit(self, action: str) -> ToolResult:
        """Execute inline dictation editing shortcut or launch on-screen keyboard."""
        act = action.lower().strip()
        if act == "open_keyboard":
            if platform.system() == "Windows":
                if hasattr(os, "startfile"):
                    os.startfile("osk.exe")  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(["osk.exe"], shell=False)
                return ToolResult(True, "Opened Windows On-Screen Keyboard (osk.exe).")
            return ToolResult(True, "On-screen keyboard requested.")

        mapping: dict[str, tuple[str, ...]] = {
            "backspace": ("backspace",),
            "delete_word": ("ctrl", "backspace"),
            "undo": ("ctrl", "z"),
            "select_all": ("ctrl", "a"),
            "new_line": ("enter",),
            "copy": ("ctrl", "c"),
            "paste": ("ctrl", "v"),
        }
        seq = mapping.get(act)
        if seq is None:
            return ToolResult(False, f"Unsupported edit '{act}'.")
        self._trigger_hotkey(*seq)
        return ToolResult(True, f"Dictation edit: {act.replace('_', ' ')}.")


def register_dictation_tools(registry: ToolRegistry, typer: ClipboardTyper) -> None:
    """Register one-shot typing and inline voice edit tools."""
    registry.register(
        "type_text",
        "Type spoken text instantly via clipboard paste",
        RiskTier.SAFE,
        lambda args: ToolResult(
            typer.paste_text(str(args.get("text", ""))),
            f"Typed: {args.get('text', '')}",
        ),
        arg_keys=("text",),
    )
    registry.register(
        "dictation_edit",
        "Perform inline editing hotkey or open on-screen keyboard",
        RiskTier.SAFE,
        lambda args: typer.edit(str(args.get("action", ""))),
        arg_keys=("action",),
    )

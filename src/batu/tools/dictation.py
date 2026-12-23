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
        system_name: Optional[str] = None,
    ) -> None:
        self._clip_get = clipboard_get
        self._clip_set = clipboard_set
        self._hotkey = send_hotkey_fn
        self._delay = float(restore_delay_s)
        self._sys = system_name or platform.system()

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
            mod = "cmd" if self._sys == "Darwin" else "ctrl"
            self._trigger_hotkey(mod, "v")
            if self._delay > 0:
                time.sleep(self._delay)
            return True
        finally:
            try:
                self._set_clipboard(prior)
            except Exception:
                pass

    def read_clipboard(self) -> ToolResult:
        """Read current text from system clipboard."""
        try:
            txt = self._get_clipboard().strip()
        except Exception as exc:
            return ToolResult(False, f"Could not read clipboard: {exc}")
        if not txt:
            return ToolResult(True, "Clipboard is empty.", data="")
        preview = txt[:320] + ("..." if len(txt) > 320 else "")
        return ToolResult(True, f"Clipboard: {preview}", data=txt)

    def edit(self, action: str, count: int = 1) -> ToolResult:
        """Execute inline dictation editing shortcut (single or multi-count) or open OS keyboard."""
        act = action.lower().strip()
        repeats = max(1, min(25, int(count or 1)))
        if act == "open_keyboard":
            if self._sys == "Windows":
                if hasattr(os, "startfile"):
                    os.startfile("osk.exe")  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(["osk.exe"], shell=False)
                return ToolResult(True, "Opened Windows On-Screen Keyboard (osk.exe).")
            if self._sys == "Darwin":
                subprocess.Popen(["open", "-a", "KeyboardViewer"], shell=False)
                return ToolResult(True, "Requested macOS Keyboard Viewer.")
            return ToolResult(True, "On-screen keyboard requested.")

        mod = "cmd" if self._sys == "Darwin" else "ctrl"
        if act == "delete_line":
            self._trigger_hotkey("home")
            if self._sys == "Darwin":
                self._trigger_hotkey("shift", "cmd", "right")
            else:
                self._trigger_hotkey("shift", "end")
            self._trigger_hotkey("backspace")
            return ToolResult(True, "Dictation edit: deleted current line.")

        if act == "delete_all":
            self._trigger_hotkey(mod, "a")
            self._trigger_hotkey("backspace")
            return ToolResult(True, "Dictation edit: deleted all text.")

        del_word = ("alt", "backspace") if self._sys == "Darwin" else ("ctrl", "backspace")
        del_next_word = ("alt", "delete") if self._sys == "Darwin" else ("ctrl", "delete")
        mapping: dict[str, tuple[str, ...]] = {
            "backspace": ("backspace",),
            "delete": ("delete",),
            "delete_word": del_word,
            "delete_next_word": del_next_word,
            "undo": (mod, "z"),
            "select_all": (mod, "a"),
            "new_line": ("enter",),
            "copy": (mod, "c"),
            "paste": (mod, "v"),
        }
        seq = mapping.get(act)
        if seq is None:
            return ToolResult(False, f"Unsupported edit '{act}'.")
        for idx in range(repeats):
            self._trigger_hotkey(*seq)
            if idx + 1 < repeats and self._delay > 0:
                time.sleep(min(0.015, self._delay))
        suffix = f" x{repeats}" if repeats > 1 else ""
        return ToolResult(True, f"Dictation edit: {act.replace('_', ' ')}{suffix}.")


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
        "Perform inline editing hotkey (backspace, backspace word, delete, delete all) or open keyboard",
        RiskTier.SAFE,
        lambda args: typer.edit(
            str(args.get("action", "")),
            count=int(args.get("count", 1) or 1),
        ),
        arg_keys=("action", "count"),
    )
    registry.register(
        "read_clipboard",
        "Read current text in system clipboard",
        RiskTier.SAFE,
        lambda _args: typer.read_clipboard(),
    )

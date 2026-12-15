"""App launching/closing, direct URL search, and window/tab/volume hotkeys."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import webbrowser
from typing import Any, Callable, Mapping, Optional
from urllib.parse import quote_plus

from rapidfuzz import fuzz, process

from ..core.registry import RiskTier, ToolRegistry, ToolResult


class AppsWebToolkit:
    """Zero-coordinate OS app launcher, direct URL search, and pynput hotkey helper."""

    _SEARCH_TEMPLATES: Mapping[str, str] = {
        "google": "https://www.google.com/search?q={q}",
        "youtube": "https://www.youtube.com/results?search_query={q}",
        "github": "https://github.com/search?q={q}",
    }

    def __init__(
        self,
        app_aliases: Mapping[str, str],
        startfile_fn: Optional[Callable[[str], None]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        open_url_fn: Optional[Callable[[str], bool]] = None,
        hotkey_fn: Optional[Callable[..., None]] = None,
    ) -> None:
        self._aliases = {k.lower().strip(): v for k, v in app_aliases.items()}
        self._startfile = startfile_fn
        self._popen = popen_fn or subprocess.Popen
        self._run = run_fn or subprocess.run
        self._open_url = open_url_fn or webbrowser.open
        self._hotkey_fn = hotkey_fn

    def _resolve_target(self, raw_name: str) -> str:
        low = raw_name.strip().lower()
        if low in self._aliases:
            return self._aliases[low]
        hit = process.extractOne(low, list(self._aliases), scorer=fuzz.ratio, score_cutoff=84.0)
        if hit is not None:
            return self._aliases[hit[0]]
        which_hit = shutil.which(low) or shutil.which(f"{low}.exe")
        if which_hit:
            return which_hit
        raise FileNotFoundError(f"App '{raw_name}' not found in configured aliases or PATH.")

    def open_app(self, name: str) -> ToolResult:
        target = self._resolve_target(name)
        if target.endswith(":") and self._startfile is not None:
            self._startfile(target)
        elif target.endswith(":") and hasattr(os, "startfile"):
            os.startfile(target)  # type: ignore[attr-defined]
        elif self._startfile is not None and target.endswith(".lnk"):
            self._startfile(target)
        else:
            cmd = shutil.which(target) or target
            self._popen([cmd], shell=False)
        return ToolResult(True, f"Opened {name} ({target}).")

    def close_app(self, name: str = "") -> ToolResult:
        clean = name.strip()
        if not clean:
            self._send_hotkey("alt", "f4")
            return ToolResult(True, "Closed active app window.")
        target = self._resolve_target(clean)
        exe = os.path.basename(target)
        if not exe.lower().endswith(".exe"):
            exe = f"{exe}.exe"
        if platform.system() == "Windows" or self._run is not subprocess.run:
            self._run(["taskkill", "/IM", exe, "/T"], capture_output=True, text=True, shell=False)
        else:
            self._run(["pkill", "-f", os.path.splitext(exe)[0]], capture_output=True, text=True, shell=False)
        return ToolResult(True, f"Closed {clean} ({exe}).", undo_hint=f"open {clean}")

    def web_search(self, engine: str, query: str) -> ToolResult:
        q = query.strip()
        if not q:
            return ToolResult(False, "Search query is empty.")
        tmpl = self._SEARCH_TEMPLATES.get(engine.lower(), self._SEARCH_TEMPLATES["google"])
        url = tmpl.format(q=quote_plus(q))
        self._open_url(url)
        return ToolResult(True, f"Searching {engine} for '{q}'.", data=url)

    def _send_hotkey(self, *keys: str) -> None:
        if self._hotkey_fn is not None:
            self._hotkey_fn(*keys)
            return
        from pynput.keyboard import Controller, Key
        kb = Controller()
        seq = [getattr(Key, k, k) for k in keys]
        for k in seq[:-1]:
            kb.press(k)
        kb.press(seq[-1])
        kb.release(seq[-1])
        for k in reversed(seq[:-1]):
            kb.release(k)

    def hotkey_action(self, action: str) -> ToolResult:
        act = action.lower().strip()
        keymap: dict[str, tuple[str, ...]] = {
            "next_tab": ("ctrl", "tab"),
            "prev_tab": ("ctrl", "shift", "tab"),
            "close_tab": ("ctrl", "w"),
            "switch_window": ("alt", "tab"),
            "minimize_window": ("cmd", "down"),
            "scroll_up": ("page_up",),
            "scroll_down": ("page_down",),
            "volume_up": ("media_volume_up",),
            "volume_down": ("media_volume_down",),
            "volume_mute": ("media_volume_mute",),
        }
        seq = keymap.get(act)
        if seq is None:
            return ToolResult(False, f"Unsupported hotkey action '{act}'.")
        self._send_hotkey(*seq)
        undo = "Ctrl+Shift+T to reopen tab" if act == "close_tab" else ""
        return ToolResult(True, f"Action executed: {act.replace('_', ' ')}.", undo_hint=undo)


def register_app_web_tools(registry: ToolRegistry, toolkit: AppsWebToolkit) -> None:
    registry.register("open_app", "Launch application from alias map or disk", RiskTier.SAFE,
                      lambda a: toolkit.open_app(str(a.get("name", ""))), arg_keys=("name",))
    registry.register("close_app", "Close active or named application", RiskTier.STATE_CHANGING,
                      lambda a: toolkit.close_app(str(a.get("name", ""))), arg_keys=("name",))
    registry.register("web_search", "Open direct URL search in browser", RiskTier.SAFE,
                      lambda a: toolkit.web_search(str(a.get("engine", "google")), str(a.get("query", ""))),
                      arg_keys=("engine", "query"))
    registry.register("hotkey_action", "Execute browser/window/volume hotkey", RiskTier.SAFE,
                      lambda a: toolkit.hotkey_action(str(a.get("action", ""))), arg_keys=("action",))

"""Listen-only user-input interrupt & double-Esc KillSwitch monitor (adapted from Freefall, MIT).

Windows uses ctypes WH_KEYBOARD_LL / WH_MOUSE_LL listen-only hooks (always calling
CallNextHookEx and never blocking/altering events). Injected agent events tagged with
OUR_TAG are ignored cleanly; real user mouse/keyboard input yields control immediately.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Any, Callable, Optional

from ..core.safety_gate import KillSwitch

OUR_TAG = 0x42415455  # 'BATU' marker for injected input filtering
ESC_KEYCODE = 0x1B if sys.platform == "win32" else (53 if sys.platform == "darwin" else 9)


class UserInputMonitor:
    """Monitors physical user keyboard/mouse activity and triggers KillSwitch on Esc x2."""

    def __init__(
        self,
        killswitch: Optional[KillSwitch] = None,
        on_user_input: Optional[Callable[[str, Optional[int], float], None]] = None,
        on_kill: Optional[Callable[[], None]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.killswitch = killswitch or KillSwitch()
        self.on_user_input = on_user_input
        self.on_kill = on_kill
        self._time = time_fn
        self.last_user_input: Optional[float] = None
        self.user_events: int = 0
        self.error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._hook_thread_id: Optional[int] = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def handle(
        self,
        kind: str,
        keycode: Optional[int],
        tagged: bool,
        now: Optional[float] = None,
    ) -> bool:
        """Process one input event; returns False if agent-tagged or killed without yield."""
        if tagged:
            return False
        ts = self._time() if now is None else float(now)
        if kind == "key_down" and keycode == ESC_KEYCODE:
            if self.killswitch.on_escape(ts):
                if self.on_kill is not None:
                    self.on_kill()
                return True
        with self._lock:
            self.last_user_input = ts
            self.user_events += 1
        if self.on_user_input is not None:
            self.on_user_input(kind, keycode, ts)
        return True

    def idle_for(self) -> float:
        """Seconds since last real user input, or +inf if none observed yet."""
        with self._lock:
            last = self.last_user_input
        if last is None:
            return float("inf")
        return max(0.0, self._time() - last)

    def user_recently_active(self, window_s: float = 1.5) -> bool:
        """True if the user moved the mouse or typed within `window_s` seconds."""
        return self.idle_for() <= max(0.05, float(window_s))

    def start(self) -> bool:
        """Start background listen-only input hook on Windows (safe no-op on headless/POSIX)."""
        if self._thread is not None:
            return self.error is None
        if sys.platform != "win32":
            return False
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run_win_hooks, name="batu-input-mon", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.5)
        return self.error is None

    def stop(self) -> None:
        """Cleanly unhook and stop the message-pump thread."""
        self._stop.set()
        if sys.platform == "win32" and self._hook_thread_id:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.PostThreadMessageW(int(self._hook_thread_id), 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._hook_thread_id = None

    def _run_win_hooks(self) -> None:
        try:
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            lresult_t = ctypes.c_ssize_t
            ulong_ptr_t = ctypes.c_size_t
            hookproc = ctypes.WINFUNCTYPE(lresult_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

            class _KBD(ctypes.Structure):
                _fields_ = [
                    ("vkCode", wintypes.DWORD),
                    ("scanCode", wintypes.DWORD),
                    ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ulong_ptr_t),
                ]

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("pt", wintypes.POINT),
                    ("mouseData", wintypes.DWORD),
                    ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ulong_ptr_t),
                ]

            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, hookproc, wintypes.HINSTANCE, wintypes.DWORD]
            user32.SetWindowsHookExW.restype = wintypes.HANDLE
            user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
            user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
            user32.CallNextHookEx.restype = lresult_t
            user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
            user32.GetMessageW.restype = ctypes.c_int

            mouse_map = {
                0x0200: "mouse_move",
                0x0201: "mouse_down",
                0x0204: "mouse_down",
                0x020A: "scroll",
            }
            mon = self

            def _kb(n_code: int, wparam: Any, lparam: Any) -> Any:
                if n_code >= 0 and int(wparam) in (0x0100, 0x0104):
                    try:
                        info = _KBD.from_address(int(lparam))
                        mon.handle("key_down", int(info.vkCode), int(info.dwExtraInfo) == OUR_TAG)
                    except Exception:
                        pass
                return user32.CallNextHookEx(None, n_code, wparam, lparam)

            def _ms(n_code: int, wparam: Any, lparam: Any) -> Any:
                kind = mouse_map.get(int(wparam))
                if n_code >= 0 and kind is not None:
                    try:
                        info = _MS.from_address(int(lparam))
                        mon.handle(kind, None, int(info.dwExtraInfo) == OUR_TAG)
                    except Exception:
                        pass
                return user32.CallNextHookEx(None, n_code, wparam, lparam)

            kb_cb = hookproc(_kb)
            ms_cb = hookproc(_ms)
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            hmod = kernel32.GetModuleHandleW(None)
            hk_kb = user32.SetWindowsHookExW(13, kb_cb, hmod, 0)  # WH_KEYBOARD_LL
            hk_ms = user32.SetWindowsHookExW(14, ms_cb, hmod, 0) if hk_kb else None  # WH_MOUSE_LL
            if not hk_kb or not hk_ms:
                if hk_kb:
                    user32.UnhookWindowsHookEx(hk_kb)
                self.error = "Unable to install listen-only Windows input hooks."
                self._ready.set()
                return

            self._hook_thread_id = int(kernel32.GetCurrentThreadId())
            self._ready.set()
            try:
                while not self._stop.is_set():
                    ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                    if ret <= 0:
                        break
            finally:
                user32.UnhookWindowsHookEx(hk_kb)
                user32.UnhookWindowsHookEx(hk_ms)
                self._hook_thread_id = None
        except Exception as exc:
            self.error = str(exc)
            self._ready.set()

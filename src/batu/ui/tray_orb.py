"""Lightweight pystray Windows tray icon + static always-on-top status dot (<20 MB RAM)."""
from __future__ import annotations

import gc
import importlib.util
import logging
import queue
import threading
from typing import Any, Callable, Mapping, Optional

from ..core.state_machine import AgentState

ORB_COLORS: Mapping[AgentState, str] = {
    AgentState.SLEEP: "#8e9297",             # Gray
    AgentState.COMMAND: "#22c55e",           # Green
    AgentState.DICTATION: "#3b82f6",         # Blue
    AgentState.AWAITING_CONFIRM: "#f59e0b",  # Orange
    AgentState.MUTED: "#ef4444",             # Red
}


class StatusOrb:
    """Minimal borderless always-on-top status dot; redraws strictly on state changes."""

    def __init__(self, enabled: bool = True, logger: Optional[logging.Logger] = None) -> None:
        self._enabled = bool(enabled)
        self._log = logger or logging.getLogger(__name__)
        self._q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self.current_color: str = ORB_COLORS[AgentState.SLEEP]

    def set_state(self, state: AgentState) -> None:
        self.current_color = ORB_COLORS.get(state, ORB_COLORS[AgentState.SLEEP])
        if self._enabled and self._thread is not None:
            self._q.put(("state", state))

    def start(self) -> None:
        if not self._enabled or self._thread is not None:
            return
        if importlib.util.find_spec("tkinter") is None:
            self._enabled = False
            return
        self._thread = threading.Thread(target=self._run_tk, name="batu-orb", daemon=True)
        self._thread.start()
        self._started.wait(timeout=1.5)

    def stop(self) -> None:
        if not self._enabled or self._thread is None:
            return
        self._q.put(("quit", None))
        self._thread.join(timeout=2.0)
        self._thread = None

    def _run_tk(self) -> None:
        tk_mod: Any = None
        root: Any = None
        canvas: Any = None
        after_id: Optional[str] = None
        last_color = ""
        try:
            import tkinter as tk
            tk_mod = tk
            tk.NoDefaultRoot()
            root = tk.Tk()
            root.title("Batu Orb")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", 0.92)
            except Exception:
                pass
            sw = root.winfo_screenwidth()
            root.geometry(f"22x22+{max(0, sw - 40)}+18")
            canvas = tk.Canvas(root, width=22, height=22, bg="#111111", highlightthickness=0)
            canvas.pack()
            dot = canvas.create_oval(3, 3, 19, 19, fill=self.current_color, outline="#ffffff", width=1)
            last_color = self.current_color

            def _drain_changes() -> None:
                nonlocal after_id, last_color
                if root is None or canvas is None:
                    return
                try:
                    while True:
                        cmd, payload = self._q.get_nowait()
                        if cmd == "quit":
                            after_id = None
                            root.quit()
                            return
                        if cmd == "state":
                            color = ORB_COLORS.get(payload, ORB_COLORS[AgentState.SLEEP])
                            if color != last_color:
                                canvas.itemconfig(dot, fill=color)
                                last_color = color
                except queue.Empty:
                    pass
                # Static poll only checks empty queue every 200ms; redraw occurs strictly on state transition
                after_id = root.after(200, _drain_changes)

            self._started.set()
            after_id = root.after(200, _drain_changes)
            root.mainloop()
        except Exception as exc:
            self._log.debug("StatusOrb disabled cleanly: %s", exc)
            self._enabled = False
            self._started.set()
        finally:
            if root is not None and after_id is not None:
                try:
                    root.after_cancel(after_id)
                except Exception:
                    pass
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass
            canvas = None
            root = None
            if tk_mod is not None:
                try:
                    tk_mod._default_root = None
                except Exception:
                    pass
            gc.collect()


class TrayController:
    """System tray icon exposing mode label, mute toggle, whisper mode, media pause & Exit."""

    def __init__(
        self,
        get_state: Callable[[], AgentState],
        on_toggle_mute: Callable[[], None],
        is_whisper_mode: Callable[[], bool],
        on_toggle_whisper: Callable[[], None],
        is_media_pause: Callable[[], bool],
        on_toggle_media_pause: Callable[[], None],
        on_exit: Callable[[], None],
        enabled: bool = True,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._get_state = get_state
        self._on_toggle_mute = on_toggle_mute
        self._is_whisper = is_whisper_mode
        self._on_toggle_whisper = on_toggle_whisper
        self._is_media_pause = is_media_pause
        self._on_toggle_media_pause = on_toggle_media_pause
        self._on_exit = on_exit
        self._enabled = bool(enabled)
        self._log = logger or logging.getLogger(__name__)
        self._icon: Any = None
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def build_circle_image(hex_color: str, size: int = 64) -> Any:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((6, 6, size - 6, size - 6), fill=hex_color, outline="#ffffff", width=3)
        return img

    def refresh(self) -> None:
        if self._icon is None:
            return
        try:
            state = self._get_state()
            self._icon.icon = self.build_circle_image(ORB_COLORS.get(state, ORB_COLORS[AgentState.SLEEP]))
            self._icon.title = f"Batu ({state.value})"
            self._icon.update_menu()
        except Exception:
            pass

    def start(self) -> None:
        if not self._enabled or self._thread is not None:
            return
        if importlib.util.find_spec("pystray") is None or importlib.util.find_spec("PIL") is None:
            self._enabled = False
            return

        def _run_tray() -> None:
            try:
                import pystray
                menu = pystray.Menu(
                    pystray.MenuItem(lambda _i: f"Mode: {self._get_state().value}", None, enabled=False),
                    pystray.MenuItem("Toggle Mute", lambda _icon, _item: self._on_toggle_mute()),
                    pystray.MenuItem(
                        "Whisper Mode",
                        lambda _icon, _item: self._on_toggle_whisper(),
                        checked=lambda _item: self._is_whisper(),
                    ),
                    pystray.MenuItem(
                        "Pause During Media",
                        lambda _icon, _item: self._on_toggle_media_pause(),
                        checked=lambda _item: self._is_media_pause(),
                    ),
                    pystray.MenuItem("Exit", lambda _icon, _item: self._on_exit()),
                )
                state = self._get_state()
                self._icon = pystray.Icon(
                    "batu",
                    self.build_circle_image(ORB_COLORS.get(state, ORB_COLORS[AgentState.SLEEP])),
                    f"Batu ({state.value})",
                    menu,
                )
                self._icon.run()
            except Exception as exc:
                self._log.debug("TrayController stopped: %s", exc)

        self._thread = threading.Thread(target=_run_tray, name="batu-tray", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

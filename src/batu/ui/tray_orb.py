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
    """Minimal always-on-top interactive Batu HUD & collapsible dot pill (<20 MB RAM, static redraw)."""

    _STATE_LABELS: Mapping[AgentState, str] = {
        AgentState.SLEEP: "SLEEP — Say 'Hey Jarvis' or click Wake",
        AgentState.COMMAND: "COMMAND — Speak or type a command",
        AgentState.DICTATION: "DICTATION — Speaking types ('stop typing' exits)",
        AgentState.AWAITING_CONFIRM: "CONFIRM — Say 'confirm' or 'cancel' (5s)",
        AgentState.MUTED: "MUTED — Click Mute to resume",
    }

    def __init__(
        self,
        enabled: bool = True,
        logger: Optional[logging.Logger] = None,
        initial_state: AgentState = AgentState.COMMAND,
        on_command: Optional[Callable[[str], None]] = None,
        on_wake: Optional[Callable[[], None]] = None,
        on_toggle_whisper: Optional[Callable[[], None]] = None,
        on_toggle_mute: Optional[Callable[[], None]] = None,
        on_exit: Optional[Callable[[], None]] = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._log = logger or logging.getLogger(__name__)
        self._q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._state = initial_state
        self.current_color: str = ORB_COLORS.get(initial_state, ORB_COLORS[AgentState.SLEEP])
        self._on_command = on_command
        self._on_wake = on_wake
        self._on_toggle_whisper = on_toggle_whisper
        self._on_toggle_mute = on_toggle_mute
        self._on_exit = on_exit

    def set_state(self, state: AgentState) -> None:
        self._state = state
        self.current_color = ORB_COLORS.get(state, ORB_COLORS[AgentState.SLEEP])
        if self._enabled and self._thread is not None:
            self._q.put(("state", state))

    def set_feedback(self, heard: Optional[str] = None, output: Optional[str] = None) -> None:
        """Update Heard / Output lines on the HUD without blocking audio or STT threads."""
        if self._enabled and self._thread is not None:
            self._q.put(("feedback", (heard, output)))

    def toggle_expand(self) -> None:
        if self._enabled and self._thread is not None:
            self._q.put(("toggle_expand", None))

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
        after_id: Optional[str] = None
        last_color = ""
        expanded = True
        try:
            import tkinter as tk
            tk_mod = tk
            tk.NoDefaultRoot()
            root = tk.Tk()
            root.title("Batu — Offline Voice & PC Agent")
            root.configure(bg="#0f172a")
            root.attributes("-topmost", True)
            try:
                root.attributes("-toolwindow", True)
            except Exception:
                pass
            root.resizable(False, False)
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            win_w, win_h = 410, 175
            root.geometry(f"{win_w}x{win_h}+{max(0, sw - win_w - 20)}+{max(0, sh - win_h - 68)}")

            hdr = tk.Frame(root, bg="#1e293b", padx=8, pady=6)
            hdr.pack(fill="x")
            dot_can = tk.Canvas(hdr, width=18, height=18, bg="#1e293b", highlightthickness=0)
            dot_can.pack(side="left")
            dot = dot_can.create_oval(2, 2, 16, 16, fill=self.current_color, outline="#ffffff", width=1)
            last_color = self.current_color

            state_lbl = tk.Label(
                hdr, text=self._STATE_LABELS.get(self._state, self._state.value),
                bg="#1e293b", fg="#f8fafc", font=("Segoe UI", 9, "bold"), anchor="w",
            )
            state_lbl.pack(side="left", padx=(6, 4), fill="x", expand=True)

            body = tk.Frame(root, bg="#0f172a", padx=10, pady=6)
            body.pack(fill="both", expand=True)

            heard_lbl = tk.Label(
                body, text="Heard: (speak into mic or type a command below)",
                bg="#0f172a", fg="#93c5fd", font=("Segoe UI", 9), anchor="w", justify="left", wraplength=386,
            )
            heard_lbl.pack(fill="x", pady=(0, 3))

            out_lbl = tk.Label(
                body, text="Output: Ready. Try 'open notepad', 'list files', or 'help'.",
                bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 9), anchor="w", justify="left", wraplength=386,
            )
            out_lbl.pack(fill="x", pady=(0, 6))

            cmd_row = tk.Frame(body, bg="#0f172a")
            cmd_row.pack(fill="x", pady=(0, 6))
            cmd_entry = tk.Entry(
                cmd_row, bg="#1e293b", fg="#f8fafc", insertbackground="#f8fafc",
                relief="flat", font=("Segoe UI", 9),
            )
            cmd_entry.pack(side="left", fill="x", expand=True, ipady=4, padx=(0, 6))

            def _submit_cmd(_evt: Any = None) -> None:
                txt = cmd_entry.get().strip()
                if not txt:
                    return
                cmd_entry.delete(0, "end")
                if self._on_command is not None:
                    self._on_command(txt)

            cmd_entry.bind("<Return>", _submit_cmd)
            tk.Button(
                cmd_row, text="Run", command=_submit_cmd,
                bg="#2563eb", fg="#ffffff", relief="flat", font=("Segoe UI", 9, "bold"), padx=10,
            ).pack(side="right")

            btn_row = tk.Frame(body, bg="#0f172a")
            btn_row.pack(fill="x")

            def _pill_toggle() -> None:
                nonlocal expanded
                expanded = not expanded
                if expanded:
                    root.overrideredirect(False)
                    try:
                        root.attributes("-toolwindow", True)
                    except Exception:
                        pass
                    body.pack(fill="both", expand=True)
                    root.geometry(f"{win_w}x{win_h}+{max(0, sw - win_w - 20)}+{max(0, sh - win_h - 68)}")
                else:
                    body.pack_forget()
                    root.overrideredirect(True)
                    root.geometry(f"220x32+{max(0, sw - 240)}+{max(0, sh - 80)}")

            for label, cb, bg in (
                ("Wake", lambda: self._on_wake() if self._on_wake else None, "#166534"),
                ("Whisper", lambda: self._on_toggle_whisper() if self._on_toggle_whisper else None, "#334155"),
                ("Mute", lambda: self._on_toggle_mute() if self._on_toggle_mute else None, "#334155"),
                ("Pill", _pill_toggle, "#334155"),
                ("Exit Batu", lambda: self._on_exit() if self._on_exit else root.quit(), "#991b1b"),
            ):
                tk.Button(
                    btn_row, text=label, command=cb, bg=bg, fg="#f8fafc",
                    relief="flat", font=("Segoe UI", 8, "bold"), padx=8, pady=2,
                ).pack(side="left", padx=(0, 5))

            hdr.bind("<Double-Button-1>", lambda _e: _pill_toggle())
            state_lbl.bind("<Double-Button-1>", lambda _e: _pill_toggle())
            root.protocol("WM_DELETE_WINDOW", _pill_toggle)

            def _drain_changes() -> None:
                nonlocal after_id, last_color
                if root is None:
                    return
                try:
                    while True:
                        cmd, payload = self._q.get_nowait()
                        if cmd == "quit":
                            after_id = None
                            root.quit()
                            return
                        if cmd == "toggle_expand":
                            _pill_toggle()
                        elif cmd == "state":
                            color = ORB_COLORS.get(payload, ORB_COLORS[AgentState.SLEEP])
                            if color != last_color:
                                dot_can.itemconfig(dot, fill=color)
                                last_color = color
                            state_lbl.config(text=self._STATE_LABELS.get(payload, str(payload)))
                        elif cmd == "feedback":
                            heard, output = payload
                            if heard is not None:
                                heard_lbl.config(text=f"Heard: {str(heard)[:110]}")
                            if output is not None:
                                out_lbl.config(text=f"Output: {str(output)[:160]}")
                except queue.Empty:
                    pass
                # Static poll only drains queued state/feedback updates every 200ms (zero 60fps animations)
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
            _drain_changes = _pill_toggle = _submit_cmd = None
            dot_can = dot = state_lbl = heard_lbl = out_lbl = None
            cmd_entry = cmd_row = btn_row = hdr = body = btn = None
            root = None
            if tk_mod is not None:
                try:
                    tk_mod._default_root = None
                except Exception:
                    pass
            gc.collect()


class TrayController:
    """System tray icon exposing mode label, show/hide HUD, wake, mute, whisper mode & Exit."""

    def __init__(
        self,
        get_state: Callable[[], AgentState],
        on_toggle_mute: Callable[[], None],
        is_whisper_mode: Callable[[], bool],
        on_toggle_whisper: Callable[[], None],
        is_media_pause: Callable[[], bool],
        on_toggle_media_pause: Callable[[], None],
        on_exit: Callable[[], None],
        on_wake: Optional[Callable[[], None]] = None,
        on_toggle_hud: Optional[Callable[[], None]] = None,
        is_voice_feedback: Optional[Callable[[], bool]] = None,
        on_toggle_voice_feedback: Optional[Callable[[], None]] = None,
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
        self._on_wake = on_wake
        self._on_toggle_hud = on_toggle_hud
        self._is_voice_feedback = is_voice_feedback
        self._on_toggle_voice_feedback = on_toggle_voice_feedback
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
                items = [
                    pystray.MenuItem(lambda _i: f"Mode: {self._get_state().value}", None, enabled=False),
                ]
                if self._on_toggle_hud is not None:
                    items.append(pystray.MenuItem("Expand / Collapse Pill", lambda _icon, _item: self._on_toggle_hud()))
                if self._on_wake is not None:
                    items.append(pystray.MenuItem("Wake (Command Mode)", lambda _icon, _item: self._on_wake()))
                items.extend([
                    pystray.MenuItem("Toggle Mute", lambda _icon, _item: self._on_toggle_mute()),
                    pystray.MenuItem(
                        "Whisper Mode",
                        lambda _icon, _item: self._on_toggle_whisper(),
                        checked=lambda _item: self._is_whisper(),
                    ),
                    *(
                        [pystray.MenuItem(
                            "Voice Feedback",
                            lambda _icon, _item: self._on_toggle_voice_feedback(),
                            checked=lambda _item: bool(self._is_voice_feedback()),
                        )]
                        if self._on_toggle_voice_feedback is not None and self._is_voice_feedback is not None
                        else []
                    ),
                    pystray.MenuItem(
                        "Pause During Media",
                        lambda _icon, _item: self._on_toggle_media_pause(),
                        checked=lambda _item: self._is_media_pause(),
                    ),
                    pystray.MenuItem("Exit", lambda _icon, _item: self._on_exit()),
                ])
                menu = pystray.Menu(*items)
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

"""Lightweight pystray Windows tray icon + static always-on-top status dot (<20 MB RAM)."""
from __future__ import annotations

import gc
import importlib.util
import logging
import platform
import queue
import threading
from typing import Any, Callable, Mapping, Optional

from ..core.redact import redact
from ..core.state_machine import AgentState

ORB_COLORS: Mapping[AgentState, str] = {
    AgentState.SLEEP: "#8e9297",             # Gray
    AgentState.COMMAND: "#22c55e",           # Green
    AgentState.DICTATION: "#3b82f6",         # Blue
    AgentState.AWAITING_CONFIRM: "#f59e0b",  # Orange
    AgentState.MUTED: "#ef4444",             # Red
}


class StatusOrb:
    """Compact translucent Liquid-Glass floating Batu HUD & collapsible pill (<20 MB RAM)."""

    _STATE_LABELS: Mapping[AgentState, str] = {
        AgentState.SLEEP: "SLEEP — Say 'Hey Batu'",
        AgentState.COMMAND: "COMMAND — Listening",
        AgentState.DICTATION: "TYPING — Speak to type",
        AgentState.AWAITING_CONFIRM: "PASSCODE — Say code / cancel",
        AgentState.MUTED: "MUTED — Click Mute",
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
        """Update Heard / Output lines on the HUD (redacting any secrets) without blocking threads."""
        safe_heard = redact(heard) if heard is not None else None
        safe_output = redact(output) if output is not None else None
        self.last_heard = safe_heard if safe_heard is not None else getattr(self, "last_heard", "")
        self.last_output = safe_output if safe_output is not None else getattr(self, "last_output", "")
        if self._enabled and self._thread is not None:
            self._q.put(("feedback", (safe_heard, safe_output)))

    def show_live_partial(self, text: str) -> None:
        """Stream partial Skydive/Early STT text into the translucent HUD."""
        clean = redact((text or "").strip())
        if clean:
            self.last_partial = clean
            self.set_feedback(heard=f"[live] {clean}")

    def show_overlay(self, kind: str, payload: Any = None) -> None:
        """Update Skydive numbered-badge summary, highlight, or dry-run card state cleanly."""
        self.last_overlay = (kind, payload)
        if kind == "clear":
            self.set_feedback(output="Overlay cleared.")
            return
        if kind == "numbers" and payload is not None:
            items = list(payload)
            summary = " | ".join(f"#{el.index}:{el.safe_name[:18]}" for el in items[:5])
            self.set_feedback(output=f"Controls: {summary}" if summary else "No numbered controls.")
            return
        if kind == "highlight" and payload is not None:
            cx, cy = payload.center
            self.set_feedback(output=f"Pointing -> #{payload.index} {payload.safe_name} ({cx},{cy})")
            return
        if kind == "preview" and payload is not None:
            self.set_feedback(output=str(payload))
            return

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
        glass_levels = (0.68, 0.44, 0.86)
        glass_idx = 0
        drag_offset = [0, 0]
        outer: Any = None
        hdr: Any = None
        body: Any = None
        dot_can: Any = None
        dot: Any = None
        state_lbl: Any = None
        heard_lbl: Any = None
        out_lbl: Any = None
        cmd_row: Any = None
        cmd_entry: Any = None
        run_btn: Any = None
        btn: Any = None
        _drag_start: Any = None
        _drag_move: Any = None
        _focus_entry: Any = None
        _enter_glass: Any = None
        _leave_glass: Any = None
        _cycle_glass: Any = None
        _pill_toggle: Any = None
        _submit_cmd: Any = None
        _drain_changes: Any = None
        try:
            import tkinter as tk
            tk_mod = tk
            tk.NoDefaultRoot()
            root = tk.Tk()
            root.title("Batu")
            glass_bg = "#0b1220"
            hdr_bg = "#131e33"
            rim_bg = "#2d3b55"
            entry_bg = "#162238"
            root.configure(bg=rim_bg)
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", glass_levels[glass_idx])
            except Exception:
                pass
            root.resizable(False, False)
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            win_w, win_h = 356, 114
            pill_w, pill_h = 186, 28
            root.geometry(f"{win_w}x{win_h}+{max(0, sw - win_w - 22)}+{max(0, sh - win_h - 68)}")

            if platform.system() == "Windows":
                try:
                    import ctypes
                    root.update_idletasks()
                    hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                    pref = ctypes.c_int(2)  # DWMWCP_ROUND on Windows 11
                    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
                except Exception:
                    pass

            outer = tk.Frame(root, bg=glass_bg, bd=0, highlightthickness=1, highlightbackground=rim_bg)
            outer.pack(fill="both", expand=True)

            hdr = tk.Frame(outer, bg=hdr_bg, padx=6, pady=3)
            hdr.pack(fill="x")
            dot_can = tk.Canvas(hdr, width=14, height=14, bg=hdr_bg, highlightthickness=0)
            dot_can.pack(side="left", padx=(0, 4))
            dot = dot_can.create_oval(2, 2, 12, 12, fill=self.current_color, outline="#e2e8f0", width=1)
            last_color = self.current_color

            state_lbl = tk.Label(
                hdr, text=self._STATE_LABELS.get(self._state, self._state.value),
                bg=hdr_bg, fg="#f1f5f9", font=("Segoe UI", 8, "bold"), anchor="w",
            )
            state_lbl.pack(side="left", fill="x", expand=True)

            def _drag_start(evt: Any) -> None:
                if root is None:
                    return
                drag_offset[0] = int(evt.x_root) - int(root.winfo_x())
                drag_offset[1] = int(evt.y_root) - int(root.winfo_y())

            def _drag_move(evt: Any) -> None:
                if root is None:
                    return
                nx = max(0, min(sw - 60, int(evt.x_root) - drag_offset[0]))
                ny = max(0, min(sh - 30, int(evt.y_root) - drag_offset[1]))
                root.geometry(f"+{nx}+{ny}")

            def _enter_glass(_evt: Any = None) -> None:
                if root is not None:
                    try:
                        root.attributes("-alpha", max(glass_levels[glass_idx], 0.88))
                    except Exception:
                        pass

            def _leave_glass(_evt: Any = None) -> None:
                if root is None or cmd_entry is None:
                    return
                try:
                    if root.focus_get() != cmd_entry:
                        root.attributes("-alpha", glass_levels[glass_idx])
                except Exception:
                    pass

            def _cycle_glass() -> None:
                nonlocal glass_idx
                glass_idx = (glass_idx + 1) % len(glass_levels)
                pct = int(round(glass_levels[glass_idx] * 100))
                if root is not None:
                    try:
                        root.attributes("-alpha", glass_levels[glass_idx])
                    except Exception:
                        pass
                if out_lbl is not None:
                    out_lbl.config(text=f"Output: Glass opacity {pct}% (drag bar to move).")

            def _pill_toggle() -> None:
                nonlocal expanded
                if root is None or body is None:
                    return
                expanded = not expanded
                cx = max(0, min(sw - (win_w if expanded else pill_w), int(root.winfo_x())))
                cy = max(0, min(sh - (win_h if expanded else pill_h) - 24, int(root.winfo_y())))
                if expanded:
                    body.pack(fill="both", expand=True)
                    root.geometry(f"{win_w}x{win_h}+{cx}+{cy}")
                else:
                    body.pack_forget()
                    root.geometry(f"{pill_w}x{pill_h}+{cx}+{cy}")

            for label, cb, bg in (
                ("Wake", lambda: self._on_wake() if self._on_wake else None, "#166534"),
                ("Whsp", lambda: self._on_toggle_whisper() if self._on_toggle_whisper else None, "#1e293b"),
                ("Mute", lambda: self._on_toggle_mute() if self._on_toggle_mute else None, "#1e293b"),
                ("Glass", _cycle_glass, "#1e293b"),
                ("Pill", _pill_toggle, "#1e293b"),
                ("X", lambda: self._on_exit() if self._on_exit else root.quit(), "#7f1d1d"),
            ):
                btn = tk.Button(
                    hdr, text=label, command=cb, bg=bg, fg="#e2e8f0",
                    activebackground="#334155", activeforeground="#ffffff",
                    relief="flat", bd=0, font=("Segoe UI", 7, "bold"), padx=4, pady=1,
                )
                btn.pack(side="left", padx=(2, 0))

            body = tk.Frame(outer, bg=glass_bg, padx=8, pady=4)
            body.pack(fill="both", expand=True)

            heard_lbl = tk.Label(
                body, text="Heard: ready...",
                bg=glass_bg, fg="#7dd3fc", font=("Segoe UI", 8), anchor="w", justify="left", wraplength=336,
            )
            heard_lbl.pack(fill="x", pady=(0, 2))

            out_lbl = tk.Label(
                body, text="Output: Batu by Ankit (@Madryon) — Say 'open whatsapp' or 'type this ...'",
                bg=glass_bg, fg="#e2e8f0", font=("Segoe UI", 8), anchor="w", justify="left", wraplength=336,
            )
            out_lbl.pack(fill="x", pady=(0, 4))

            cmd_row = tk.Frame(body, bg=glass_bg)
            cmd_row.pack(fill="x")
            cmd_entry = tk.Entry(
                cmd_row, bg=entry_bg, fg="#f8fafc", insertbackground="#38bdf8",
                relief="flat", highlightthickness=1, highlightbackground="#334155", font=("Segoe UI", 8),
            )
            cmd_entry.pack(side="left", fill="x", expand=True, ipady=2, padx=(0, 4))

            def _focus_entry(_evt: Any = None) -> None:
                if root is None or cmd_entry is None:
                    return
                try:
                    root.focus_force()
                    cmd_entry.focus_set()
                    root.attributes("-alpha", 0.90)
                except Exception:
                    pass

            def _submit_cmd(_evt: Any = None) -> None:
                if cmd_entry is None:
                    return
                txt = cmd_entry.get().strip()
                if not txt:
                    return
                cmd_entry.delete(0, "end")
                if self._on_command is not None:
                    self._on_command(txt)

            cmd_entry.bind("<Button-1>", _focus_entry)
            cmd_entry.bind("<FocusOut>", _leave_glass)
            cmd_entry.bind("<Return>", _submit_cmd)

            run_btn = tk.Button(
                cmd_row, text="Run", command=_submit_cmd,
                bg="#0284c7", fg="#ffffff", relief="flat", bd=0, font=("Segoe UI", 8, "bold"), padx=8, pady=1,
            )
            run_btn.pack(side="right")

            for drag_w in (outer, hdr, dot_can, state_lbl, body, heard_lbl, out_lbl):
                drag_w.bind("<ButtonPress-1>", _drag_start)
                drag_w.bind("<B1-Motion>", _drag_move)
            hdr.bind("<Double-Button-1>", lambda _e: _pill_toggle())
            state_lbl.bind("<Double-Button-1>", lambda _e: _pill_toggle())
            root.bind("<Enter>", _enter_glass)
            root.bind("<Leave>", _leave_glass)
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
                                heard_lbl.config(text=f"Heard: {str(heard)[:95]}")
                            if output is not None:
                                out_lbl.config(text=f"Output: {str(output)[:135]}")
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
            _drag_start = _drag_move = _focus_entry = _enter_glass = _leave_glass = None
            _cycle_glass = _pill_toggle = _submit_cmd = _drain_changes = None
            dot_can = dot = state_lbl = heard_lbl = out_lbl = run_btn = None
            cmd_entry = cmd_row = hdr = body = outer = btn = None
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
        is_dry_run: Optional[Callable[[], bool]] = None,
        on_toggle_dry_run: Optional[Callable[[], None]] = None,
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
        self._is_dry_run = is_dry_run
        self._on_toggle_dry_run = on_toggle_dry_run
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
                    *(
                        [pystray.MenuItem(
                            "Dry-Run Click Preview",
                            lambda _icon, _item: self._on_toggle_dry_run(),
                            checked=lambda _item: bool(self._is_dry_run()),
                        )]
                        if self._on_toggle_dry_run is not None and self._is_dry_run is not None
                        else []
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

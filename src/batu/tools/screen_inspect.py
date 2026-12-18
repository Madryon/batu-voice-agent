"""Cross-platform active window UI inspector, password masker & numbered target resolver.

Adapted from audited walidboulanouar/freefall (elements/windows) & saadkamal/opensky (numbers, MIT).
Never exposes password field contents and enforces Freefall SafetyGate before clicking targets.
"""
from __future__ import annotations

import json
import logging
import platform
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from rapidfuzz import fuzz

from ..core.safety_gate import SafetyGate, SafetyVerdict

_PWD_HINT_RE = re.compile(r"\b(?:password|passcode|passphrase|pin|cvv|secret|otp)\b", re.I)


@dataclass(frozen=True)
class UIElement:
    """One interactive control or child widget inside the foreground window."""

    index: int
    role: str
    name: str
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    enabled: bool = True
    is_password: bool = False

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + max(0, self.width) // 2, self.y + max(0, self.height) // 2)

    @property
    def safe_name(self) -> str:
        if self.is_password:
            return "[password field]"
        return self.name.strip() or self.role


@dataclass(frozen=True)
class ScreenSnapshot:
    """Redacted compact representation of the current active window and its labeled controls."""

    window_title: str
    process_name: str
    elements: tuple[UIElement, ...]
    captured_at: float = 0.0

    def to_compact_text(self, max_items: int = 24) -> str:
        head = f"Window: {self.window_title or '(desktop)'}"
        if self.process_name:
            head += f" [{self.process_name}]"
        lines = [head]
        for el in self.elements[:max_items]:
            lines.append(f"  #{el.index} [{el.role}] {el.safe_name} @({el.x},{el.y},{el.width}x{el.height})")
        if len(self.elements) > max_items:
            lines.append(f"  ... (+{len(self.elements) - max_items} more controls)")
        return "\n".join(lines)


InspectProviderFn = Callable[[], ScreenSnapshot]
PointerActionFn = Callable[[str, int, int], bool]


class ScreenInspector:
    """Captures active UI controls safely, resolves voice targets / #N badges & clicks with gating."""

    def __init__(
        self,
        inspect_fn: Optional[InspectProviderFn] = None,
        pointer_fn: Optional[PointerActionFn] = None,
        safety_gate: Optional[SafetyGate] = None,
        system_name: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._inspect_fn = inspect_fn
        self._pointer_fn = pointer_fn
        self._gate = safety_gate or SafetyGate()
        self._sys = system_name or platform.system()
        self._log = logger or logging.getLogger(__name__)
        self._last_snapshot: Optional[ScreenSnapshot] = None

    @property
    def last_snapshot(self) -> Optional[ScreenSnapshot]:
        return self._last_snapshot

    @staticmethod
    def _default_pointer(kind: str, x: int, y: int) -> bool:
        try:
            from pynput.mouse import Button, Controller

            mouse = Controller()
            mouse.position = (int(x), int(y))
            if kind == "click":
                mouse.click(Button.left, 1)
            elif kind == "double":
                mouse.click(Button.left, 2)
            return True
        except Exception:
            return False

    def _win_ctypes_snapshot(self) -> ScreenSnapshot:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = user32.GetForegroundWindow()
        title = ""
        elements: list[UIElement] = []
        if hwnd:
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(max(1, length + 2))
            user32.GetWindowTextW(hwnd, buf, len(buf))
            title = buf.value.strip()

            enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            rect = wintypes.RECT()

            def _cb(child: int, _lp: int) -> bool:
                if len(elements) >= 40:
                    return False
                if not user32.IsWindowVisible(child):
                    return True
                clen = user32.GetWindowTextLengthW(child)
                cbuf = ctypes.create_unicode_buffer(max(1, clen + 2))
                user32.GetWindowTextW(child, cbuf, len(cbuf))
                cls_buf = ctypes.create_unicode_buffer(64)
                user32.GetClassNameW(child, cls_buf, 64)
                text = cbuf.value.strip()
                cls_name = cls_buf.value.strip() or "Control"
                if not text and "edit" not in cls_name.lower():
                    return True
                user32.GetWindowRect(child, ctypes.byref(rect))
                is_pwd = bool(_PWD_HINT_RE.search(text)) or (
                    user32.SendMessageW(child, 0x00D2, 0, 0) != 0 if "edit" in cls_name.lower() else False  # EM_GETPASSWORDCHAR
                )
                elements.append(
                    UIElement(
                        index=len(elements) + 1,
                        role=cls_name,
                        name="" if is_pwd else text[:120],
                        x=int(rect.left),
                        y=int(rect.top),
                        width=max(0, int(rect.right - rect.left)),
                        height=max(0, int(rect.bottom - rect.top)),
                        enabled=bool(user32.IsWindowEnabled(child)),
                        is_password=is_pwd,
                    )
                )
                return True

            cb = enum_proc(_cb)
            user32.EnumChildWindows(hwnd, cb, 0)

        return ScreenSnapshot(
            window_title=title,
            process_name="",
            elements=tuple(elements),
            captured_at=time.monotonic(),
        )

    def _win_uia_fallback(self, title: str) -> list[UIElement]:
        """Lightweight Windows UI Automation fallback when HWND children are hidden (Electron/browsers)."""
        ps_script = (
            "Add-Type -AssemblyName UIAutomationClient; "
            "$root=[System.Windows.Automation.AutomationElement]::FocusedElement; "
            "if ($null -eq $root) { $root=[System.Windows.Automation.AutomationElement]::RootElement } "
            "$w=[System.Windows.Automation.TreeWalker]::ControlViewWalker; "
            "$cur=$root; for($i=0;$i -lt 5;$i++){ $p=$w.GetParent($cur); "
            "if($null -eq $p -or $p.Current.Name -eq 'Desktop 1'){break}; $cur=$p }; "
            "$cond=New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::IsEnabledProperty,$true); "
            "$all=$cur.FindAll([System.Windows.Automation.TreeScope]::Descendants,$cond); "
            "$out=@(); foreach($e in $all){ "
            "if($out.Count -ge 30){break}; "
            "$nm=[string]$e.Current.Name; $rl=[string]$e.Current.ControlType.ProgrammaticName; "
            "$isPwd=[bool]$e.Current.IsPassword; $rc=$e.Current.BoundingRectangle; "
            "if(([string]::IsNullOrWhiteSpace($nm) -and -not $isPwd) -or $rc.Width -le 0){continue}; "
            "$out += @{role=$rl;name=$(if($isPwd){''}else{$nm});pwd=$isPwd;x=[int]$rc.X;y=[int]$rc.Y;w=[int]$rc.Width;h=[int]$rc.Height} }; "
            "$out | ConvertTo-Json -Compress"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=3.0,
                shell=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            raw = json.loads(proc.stdout.strip())
            rows = raw if isinstance(raw, list) else [raw]
            out: list[UIElement] = []
            for idx, r in enumerate(rows[:30], start=1):
                if not isinstance(r, dict):
                    continue
                nm = str(r.get("name", ""))
                is_pwd = bool(r.get("pwd", False)) or bool(_PWD_HINT_RE.search(nm))
                out.append(
                    UIElement(
                        index=idx,
                        role=str(r.get("role", "Control")).replace("ControlType.", ""),
                        name="" if is_pwd else nm[:120],
                        x=int(r.get("x", 0)),
                        y=int(r.get("y", 0)),
                        width=max(0, int(r.get("w", 0))),
                        height=max(0, int(r.get("h", 0))),
                        enabled=True,
                        is_password=is_pwd,
                    )
                )
            return out
        except Exception as exc:
            self._log.debug("UIA fallback skipped for %r: %s", title, exc)
            return []

    def inspect(self) -> ScreenSnapshot:
        """Inspect active window controls cleanly across OSes (injectable in tests)."""
        if self._inspect_fn is not None:
            snap = self._inspect_fn()
            self._last_snapshot = snap
            return snap

        if self._sys == "Windows":
            snap = self._win_ctypes_snapshot()
            if len(snap.elements) < 2:
                uia = self._win_uia_fallback(snap.window_title)
                if uia:
                    snap = ScreenSnapshot(
                        window_title=snap.window_title,
                        process_name=snap.process_name,
                        elements=tuple(uia),
                        captured_at=snap.captured_at,
                    )
            self._last_snapshot = snap
            return snap

        snap = ScreenSnapshot(window_title=f"{self._sys} desktop", process_name="", elements=(), captured_at=time.monotonic())
        self._last_snapshot = snap
        return snap

    def resolve_target(
        self,
        query: str,
        snapshot: Optional[ScreenSnapshot] = None,
        *,
        min_score: float = 58.0,
    ) -> Optional[UIElement]:
        """Find element by `#N` badge index or fuzzy control name against active snapshot."""
        snap = snapshot or self._last_snapshot or self.inspect()
        clean = query.strip()
        if not clean or not snap.elements:
            return None

        m = re.match(r"^(?:#|number\s+|num\s+)?(?P<idx>\d+)$", clean, re.I)
        if m:
            idx = int(m.group("idx"))
            for el in snap.elements:
                if el.index == idx:
                    return el
            return None

        q_low = clean.lower()
        exact = [el for el in snap.elements if el.name.strip().lower() == q_low]
        if exact:
            return exact[0]
        contains = [el for el in snap.elements if q_low in el.name.strip().lower()]
        if contains:
            return contains[0]

        best_el: Optional[UIElement] = None
        best_score = 0.0
        for el in snap.elements:
            if not el.name:
                continue
            sc = float(fuzz.token_set_ratio(q_low, el.name.lower()))
            if sc >= min_score and sc > best_score:
                best_score = sc
                best_el = el
        return best_el

    def evaluate_click_safety(self, target: UIElement) -> SafetyVerdict:
        """Apply Freefall SafetyGate checks before clicking/pointing at a resolved element."""
        return self._gate.check_target_action(
            "click",
            target_name=target.safe_name,
            is_password=target.is_password,
        )

    def perform_pointer(
        self,
        kind: str,
        target_query: str,
        *,
        snapshot: Optional[ScreenSnapshot] = None,
        dry_run: bool = False,
        confirmed: bool = False,
    ) -> tuple[bool, str, Optional[UIElement], Optional[SafetyVerdict]]:
        """Resolve UI control, verify safety verdict, and execute/preview click or point."""
        el = self.resolve_target(target_query, snapshot=snapshot)
        if el is None:
            return (False, f"No matching UI control found for '{target_query}'.", None, None)

        verdict = self.evaluate_click_safety(el)
        if verdict.denied:
            return (False, verdict.reason, el, verdict)
        if kind in ("click", "double") and verdict.needs_confirm and not confirmed and not dry_run:
            return (False, verdict.reason, el, verdict)

        cx, cy = el.center
        if dry_run:
            note = " [would ask confirm]" if verdict.needs_confirm else ""
            return (True, f"Dry-run: would {kind} #{el.index} '{el.safe_name}' at ({cx}, {cy}){note}.", el, verdict)
        if cx <= 0 and cy <= 0:
            return (False, f"Found #{el.index} '{el.safe_name}' without screen coordinates.", el, verdict)

        fn = self._pointer_fn or self._default_pointer
        ok = bool(fn(kind, cx, cy))
        if ok:
            verb = "Clicked" if kind == "click" else ("Double-clicked" if kind == "double" else "Pointing at")
            return (True, f"{verb} #{el.index} '{el.safe_name}'.", el, verdict)
        return (False, f"Pointer backend failed for '{el.safe_name}'.", el, verdict)

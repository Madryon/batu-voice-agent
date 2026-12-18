"""Cross-platform PC power, terminal CLI, system info, time, notes & screenshot tools."""
from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.memory import MemoryStore
from ..core.redact import redact
from ..core.registry import RiskTier, ToolRegistry, ToolResult
from ..core.safety_gate import SafetyGate
from .filesystem import FilesystemNavigator


class SystemCLIToolkit:
    """Cross-OS power, dev CLI, system telemetry, SQLite notes & screenshot runner (shell=False)."""

    def __init__(
        self,
        navigator: FilesystemNavigator,
        memory: Optional[MemoryStore] = None,
        screenshots_dir: Optional[Path] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
        system_name: Optional[str] = None,
    ) -> None:
        self._nav = navigator
        self._memory = memory
        self._screenshots_dir = screenshots_dir or (Path.cwd() / "data" / "screenshots")
        self._run = run_fn or subprocess.run
        self._popen = popen_fn or subprocess.Popen
        self._sys = system_name or platform.system()

    def system_power(self, action: str) -> ToolResult:
        act = action.lower().strip()
        if self._sys == "Darwin":
            cmds = {
                "shutdown": ["osascript", "-e", 'tell application "System Events" to shut down'],
                "restart": ["osascript", "-e", 'tell application "System Events" to restart'],
                "sleep": ["pmset", "sleepnow"],
                "lock": ["pmset", "displaysleepnow"],
            }
        elif self._sys == "Linux":
            cmds = {
                "shutdown": ["systemctl", "poweroff"],
                "restart": ["systemctl", "reboot"],
                "sleep": ["systemctl", "suspend"],
                "lock": ["loginctl", "lock-session"],
            }
        else:
            cmds = {
                "shutdown": ["shutdown", "/s", "/t", "5"],
                "restart": ["shutdown", "/r", "/t", "5"],
                "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
                "lock": ["rundll32.exe", "user32.dll,LockWorkStation"],
            }
        argv = cmds.get(act)
        if argv is None:
            return ToolResult(False, f"Unsupported power action '{act}'.")
        self._run(argv, check=False, shell=False)
        return ToolResult(True, f"Power action initiated: {act}.")

    def cancel_shutdown(self) -> ToolResult:
        if self._sys == "Linux":
            self._run(["shutdown", "-c"], check=False, shell=False)
        else:
            self._run(["shutdown", "/a"], check=False, shell=False)
        return ToolResult(True, "Cancelled pending PC shutdown.")

    def sys_info(self) -> ToolResult:
        """Report portable cross-OS CPU, RAM, disk, and battery metrics."""
        import psutil
        vm = psutil.virtual_memory()
        free_gb = vm.available / (1024.0 ** 3)
        tot_gb = vm.total / (1024.0 ** 3)
        cpu = psutil.cpu_percent(interval=0.1)
        disk = psutil.disk_usage(str(self._nav.current_dir))
        disk_free_gb = disk.free / (1024.0 ** 3)
        parts = [
            f"{self._sys} ({platform.node()})",
            f"CPU {cpu:.0f}%",
            f"RAM free {free_gb:.1f}/{tot_gb:.1f} GB",
            f"Disk free {disk_free_gb:.1f} GB",
        ]
        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                plug = "charging" if batt.power_plugged else "on battery"
                parts.append(f"Battery {batt.percent:.0f}% ({plug})")
        except Exception:
            pass
        return ToolResult(True, " | ".join(parts))

    def tell_time(self) -> ToolResult:
        now = datetime.now()
        return ToolResult(True, now.strftime("%I:%M %p, %A %d %B %Y").lstrip("0"))

    def take_note(self, text: str) -> ToolResult:
        clean = text.strip()
        if not clean:
            return ToolResult(False, "Say what note to save, e.g. 'take note call Alex'.")
        if self._memory is None:
            return ToolResult(False, "Notes memory store unavailable.")
        nid = self._memory.add_note(clean)
        return ToolResult(True, f"Saved note #{nid}: {clean}")

    def list_notes(self) -> ToolResult:
        if self._memory is None:
            return ToolResult(False, "Notes memory store unavailable.")
        items = self._memory.list_notes(limit=8)
        if not items:
            return ToolResult(True, "No saved notes yet.")
        return ToolResult(True, "Notes: " + " | ".join(items), data=items)

    def take_screenshot(self) -> ToolResult:
        self._screenshots_dir.mkdir(parents=True, exist_ok=True)
        dest = (self._screenshots_dir / f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png").resolve()
        if self._run is not subprocess.run:
            self._run(["screenshot", str(dest)], check=False, shell=False)
            return ToolResult(True, f"Screenshot saved to {dest.name}", data=str(dest))
        if self._sys in ("Windows", "Darwin"):
            try:
                from PIL import ImageGrab
                img = ImageGrab.grab()
                img.save(str(dest))
                return ToolResult(True, f"Screenshot saved: {dest}", data=str(dest))
            except Exception as exc:
                return ToolResult(False, f"Screenshot failed: {exc}")
        for tool_cmd in (
            ["gnome-screenshot", "-f", str(dest)],
            ["scrot", str(dest)],
            ["import", "-window", "root", str(dest)],
        ):
            if shutil.which(tool_cmd[0]):
                res = self._run(tool_cmd, capture_output=True, text=True, check=False, shell=False)
                if int(getattr(res, "returncode", 1)) == 0 and dest.is_file():
                    return ToolResult(True, f"Screenshot saved: {dest}", data=str(dest))
        return ToolResult(False, "No screenshot tool available (install gnome-screenshot or scrot).")

    def dev_cli(self, action: str, target: str = "") -> ToolResult:
        act = action.lower().strip()
        cwd = str(self._nav.current_dir)
        if act == "list_files":
            items = sorted(self._nav.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            preview = ", ".join(p.name + ("/" if p.is_dir() else "") for p in items[:25])
            return ToolResult(True, f"Files in {cwd}: {preview or '(empty)'}", data=[p.name for p in items])
        if act == "open_terminal":
            if self._sys == "Darwin":
                self._popen(["open", "-a", "Terminal", cwd], shell=False)
            elif self._sys == "Linux":
                for term_cmd in (
                    ["x-terminal-emulator", f"--working-directory={cwd}"],
                    ["gnome-terminal", f"--working-directory={cwd}"],
                    ["konsole", "--workdir", cwd],
                ):
                    if shutil.which(term_cmd[0]):
                        self._popen(term_cmd, shell=False)
                        return ToolResult(True, f"Opened terminal in {cwd}.")
                self._popen(["xterm"], cwd=cwd, shell=False)
            else:
                if shutil.which("wt"):
                    self._popen(["wt", "-d", cwd], shell=False)
                else:
                    self._popen(["cmd.exe", "/k", "cd", "/d", cwd], shell=False)
            return ToolResult(True, f"Opened Terminal in {cwd}.")
        if act == "git_status":
            proc = self._run(["git", "status", "-sb"], cwd=cwd, capture_output=True, text=True, timeout=15, shell=False)
            out = (proc.stdout or proc.stderr or "").strip()
            return ToolResult(proc.returncode == 0, out or "git status complete.")
        if act == "git_pull":
            proc = self._run(["git", "pull"], cwd=cwd, capture_output=True, text=True, timeout=30, shell=False)
            out = (proc.stdout or proc.stderr or "").strip()
            return ToolResult(proc.returncode == 0, out or "git pull complete.")
        if act == "run_python":
            py_file = (self._nav.current_dir / target.strip()).resolve()
            if not py_file.is_file() or py_file.suffix.lower() != ".py":
                return ToolResult(False, f"Python file not found: {target}")
            proc = self._run([sys.executable, str(py_file)], cwd=cwd, capture_output=True, text=True, timeout=30, shell=False)
            out = ((proc.stdout or "") + (proc.stderr or "")).strip()[:800]
            return ToolResult(proc.returncode == 0, out or f"Ran {py_file.name} (exit {proc.returncode}).")
        return ToolResult(False, f"Unsupported dev CLI shortcut '{act}'.")

    def raw_cli(self, cmd: str) -> ToolResult:
        """Validate with Freefall SafetyGate then execute tokenized command (NEVER shell=True)."""
        raw = cmd.strip()
        if not raw:
            return ToolResult(False, "Empty CLI command.")
        verdict = SafetyGate().check_shell_command(raw)
        if verdict.denied:
            return ToolResult(False, verdict.reason)
        argv = shlex.split(raw, posix=(os.name != "nt"))
        if not argv:
            return ToolResult(False, "Empty CLI command.")
        proc = self._run(argv, cwd=str(self._nav.current_dir), capture_output=True, text=True, timeout=30, shell=False)
        out = redact(((proc.stdout or "") + (proc.stderr or "")).strip()[:800])
        return ToolResult(proc.returncode == 0, out or f"Executed '{argv[0]}' (exit {proc.returncode}).")


def register_system_cli_tools(registry: ToolRegistry, cli: SystemCLIToolkit) -> None:
    registry.register(
        "system_power",
        "PC shutdown, restart, sleep, or lock screen",
        RiskTier.DESTRUCTIVE,
        lambda a: cli.system_power(str(a.get("action", ""))),
        confirm_prompt="Confirm PC {action}? Say passcode or 'confirm'.",
        arg_keys=("action",),
    )
    registry.register(
        "cancel_shutdown",
        "Abort scheduled shutdown immediately",
        RiskTier.SAFE,
        lambda _a: cli.cancel_shutdown(),
    )
    registry.register(
        "sys_info",
        "Report live CPU, RAM, disk, and battery metrics",
        RiskTier.SAFE,
        lambda _a: cli.sys_info(),
    )
    registry.register(
        "tell_time",
        "Report current local time and date",
        RiskTier.SAFE,
        lambda _a: cli.tell_time(),
    )
    registry.register(
        "take_note",
        "Save a persistent note to local flash-drive SQLite memory",
        RiskTier.SAFE,
        lambda a: cli.take_note(str(a.get("text", ""))),
        arg_keys=("text",),
    )
    registry.register(
        "list_notes",
        "Read saved notes from portable flash-drive SQLite memory",
        RiskTier.SAFE,
        lambda _a: cli.list_notes(),
    )
    registry.register(
        "take_screenshot",
        "Capture desktop screenshot into data/screenshots/",
        RiskTier.SAFE,
        lambda _a: cli.take_screenshot(),
    )
    registry.register(
        "dev_cli",
        "Safe developer CLI shortcut in current_dir (shell=False)",
        RiskTier.SAFE,
        lambda a: cli.dev_cli(str(a.get("action", "")), str(a.get("target", ""))),
        arg_keys=("action", "target"),
    )
    registry.register(
        "raw_cli",
        "Preview and run tokenized CLI command (requires confirmation)",
        RiskTier.DESTRUCTIVE,
        lambda a: cli.raw_cli(str(a.get("cmd", ""))),
        confirm_prompt="Preview command: `{cmd}`. Say 'confirm' to execute or 'cancel'.",
        arg_keys=("cmd",),
    )

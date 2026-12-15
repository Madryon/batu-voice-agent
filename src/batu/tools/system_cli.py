"""PC power controls, safe developer CLI shortcuts (shell=False), and confirmed raw CLI preview."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.registry import RiskTier, ToolRegistry, ToolResult
from .filesystem import FilesystemNavigator


class SystemCLIToolkit:
    """Safe power & developer CLI runner operating in current_dir strictly without shell=True."""

    def __init__(
        self,
        navigator: FilesystemNavigator,
        run_fn: Optional[Callable[..., Any]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._nav = navigator
        self._run = run_fn or subprocess.run
        self._popen = popen_fn or subprocess.Popen

    def system_power(self, action: str) -> ToolResult:
        act = action.lower().strip()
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
        self._run(["shutdown", "/a"], check=False, shell=False)
        return ToolResult(True, "Cancelled pending PC shutdown.")

    def dev_cli(self, action: str, target: str = "") -> ToolResult:
        act = action.lower().strip()
        cwd = str(self._nav.current_dir)
        if act == "list_files":
            items = sorted(self._nav.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            preview = ", ".join(p.name + ("/" if p.is_dir() else "") for p in items[:25])
            return ToolResult(True, f"Files in {cwd}: {preview or '(empty)'}", data=[p.name for p in items])
        if act == "open_terminal":
            self._popen(["wt", "-d", cwd], shell=False)
            return ToolResult(True, f"Opened Windows Terminal in {cwd}.")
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
        """Execute user-confirmed command directly with shlex tokenization (NEVER shell=True)."""
        raw = cmd.strip()
        if not raw:
            return ToolResult(False, "Empty CLI command.")
        argv = shlex.split(raw, posix=(os.name != "nt"))
        if not argv:
            return ToolResult(False, "Empty CLI command.")
        proc = self._run(argv, cwd=str(self._nav.current_dir), capture_output=True, text=True, timeout=30, shell=False)
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()[:800]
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

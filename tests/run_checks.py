#!/usr/bin/env python3
"""Automated verification suite for voice_agent.py and brave_agent.py."""
from __future__ import annotations

import importlib.util
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(name: str, cmd: list[str], stdin_text: str | None = None) -> None:
    print(f"==> Running {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        input=stdin_text,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"FAILED {name} (exit {proc.returncode})")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "(no output)"
    print(f"    PASS ({tail})")


def main() -> int:
    for script in ("voice_agent.py", "brave_agent.py", "tests/run_checks.py"):
        py_compile.compile(str(ROOT / script), doraise=True)
    print("==> py_compile PASS")

    _run("voice_agent --selftest", [sys.executable, str(ROOT / "voice_agent.py"), "--selftest"])
    _run("brave_agent --selftest", [sys.executable, str(ROOT / "brave_agent.py"), "--selftest"])
    _run("voice_agent --help", [sys.executable, str(ROOT / "voice_agent.py"), "--help"])

    if importlib.util.find_spec("playwright") is not None:
        _run("voice_agent --doctor", [sys.executable, str(ROOT / "voice_agent.py"), "--doctor"])
        _run("voice_agent --offline smoke",
             [sys.executable, str(ROOT / "voice_agent.py"), "--offline", "--no-tts"],
             stdin_text="quota\nexit\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

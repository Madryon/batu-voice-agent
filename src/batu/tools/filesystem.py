"""Stateful current_dir navigation, fuzzy subfolder open, VS Code, and SQLite FTS5 search."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rapidfuzz import fuzz, process

from ..core.memory import MemoryStore
from ..core.registry import RiskTier, ToolRegistry, ToolResult


class FilesystemNavigator:
    """Stateful filesystem navigation backed by SQLite FTS5 file search."""

    def __init__(
        self,
        memory: Optional[MemoryStore] = None,
        initial_dir: Optional[Path] = None,
        index_roots: Sequence[str] = ("~/Desktop", "~/Documents", "~/Downloads", "."),
        max_index_files: int = 5000,
        startfile_fn: Optional[Callable[[str], None]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._memory = memory
        self.current_dir = (initial_dir or Path.home()).resolve()
        self._index_roots = [Path(r).expanduser().resolve() for r in index_roots]
        self._max_index = int(max_index_files)
        self._startfile = startfile_fn
        self._popen = popen_fn or subprocess.Popen
        self._indexed = False

    def _shortcuts(self) -> dict[str, Path]:
        home = Path.home()
        desktop_od = home / "OneDrive" / "Desktop"
        docs_od = home / "OneDrive" / "Documents"
        return {
            "home": home,
            "desktop": desktop_od if desktop_od.is_dir() else (home / "Desktop"),
            "documents": docs_od if docs_od.is_dir() else (home / "Documents"),
            "docs": docs_od if docs_od.is_dir() else (home / "Documents"),
            "downloads": home / "Downloads",
            "projects": Path.cwd(),
        }

    def goto(self, shortcut: str) -> ToolResult:
        target = self._shortcuts().get(shortcut.strip().lower())
        if target is None or not target.is_dir():
            return ToolResult(False, f"Folder shortcut '{shortcut}' not found on disk.")
        self.current_dir = target.resolve()
        return ToolResult(True, f"Current folder: {self.current_dir}")

    def open_folder(self, name: str) -> ToolResult:
        raw_q = name.strip().strip("'\"")
        q = raw_q.lower()
        if not q:
            return ToolResult(False, "Specify a folder name.")
        shortcut_hit = self._shortcuts().get(q)
        if shortcut_hit is not None and shortcut_hit.is_dir():
            self.current_dir = shortcut_hit.resolve()
            return ToolResult(True, f"Current folder: {self.current_dir}")
        direct = Path(raw_q).expanduser()
        if (direct.is_absolute() or "\\" in raw_q or "/" in raw_q) and direct.is_dir():
            self.current_dir = direct.resolve()
            return ToolResult(True, f"Current folder: {self.current_dir}")
        subdirs = [d for d in self.current_dir.iterdir() if d.is_dir()]
        names = [d.name.lower() for d in subdirs]
        for idx, nm in enumerate(names):
            if nm == q:
                self.current_dir = subdirs[idx].resolve()
                return ToolResult(True, f"Current folder: {self.current_dir}")
        hit = process.extractOne(q, names, scorer=fuzz.ratio, score_cutoff=75.0)
        if hit is not None:
            self.current_dir = subdirs[names.index(hit[0])].resolve()
            return ToolResult(True, f"Current folder: {self.current_dir}")
        return ToolResult(False, f"No matching subfolder '{name}' inside {self.current_dir}.")

    def go_back(self) -> ToolResult:
        self.current_dir = self.current_dir.parent.resolve()
        return ToolResult(True, f"Current folder: {self.current_dir}")

    def show_current(self) -> ToolResult:
        if self._startfile is not None:
            self._startfile(str(self.current_dir))
        elif hasattr(os, "startfile") and platform.system() == "Windows":
            os.startfile(str(self.current_dir))  # type: ignore[attr-defined]
        else:
            opener = "open" if platform.system() == "Darwin" else "xdg-open"
            self._popen([opener, str(self.current_dir)], shell=False)
        return ToolResult(True, f"Opened Explorer at {self.current_dir}")

    def create_folder(self, name: str) -> ToolResult:
        clean = name.strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            return ToolResult(False, f"Invalid folder name '{name}'.")
        dest = (self.current_dir / clean).resolve()
        if dest.parent != self.current_dir:
            return ToolResult(False, "Folder creation escaped current directory.")
        dest.mkdir(exist_ok=True)
        return ToolResult(True, f"Created folder: {dest}", undo_hint=f"rmdir {dest}")

    def open_in_vscode(self, target: str) -> ToolResult:
        q = target.strip()
        cand = (self.current_dir / q).resolve()
        if not cand.exists() and self.current_dir.is_dir():
            items = [p for p in self.current_dir.iterdir()]
            names = [p.name.lower() for p in items]
            hit = process.extractOne(q.lower(), names, scorer=fuzz.ratio, score_cutoff=75.0)
            if hit is not None:
                cand = items[names.index(hit[0])].resolve()
        if not cand.exists():
            return ToolResult(False, f"Target '{target}' not found in {self.current_dir}.")
        exe = shutil.which("code") or "code"
        self._popen([exe, str(cand)], shell=False)
        return ToolResult(True, f"Opened {cand.name} in VS Code.")

    def find_file(self, query: str) -> ToolResult:
        if self._memory is None:
            return ToolResult(False, "File search memory store not configured.")
        if not self._indexed:
            self._memory.index_directories(self._index_roots, max_files=self._max_index)
            self._indexed = True
        matches = self._memory.search_files(query, limit=25)
        if not matches:
            return ToolResult(True, f"No files matched '{query}'.", data=[])
        lines = [f"Found {len(matches)} match(es) for '{query}':"]
        lines.extend(f"  - {p}" for p in matches[:10])
        return ToolResult(True, "\n".join(lines), data=[str(p) for p in matches])


def register_filesystem_tools(registry: ToolRegistry, nav: FilesystemNavigator) -> None:
    registry.register("fs_goto", "Jump to desktop, downloads, documents, home, or projects",
                      RiskTier.SAFE, lambda a: nav.goto(str(a.get("target", ""))), arg_keys=("target",))
    registry.register("fs_open_folder", "Open fuzzy-matched subfolder inside current_dir",
                      RiskTier.SAFE, lambda a: nav.open_folder(str(a.get("name", ""))), arg_keys=("name",))
    registry.register("fs_back", "Move to parent directory", RiskTier.SAFE, lambda _a: nav.go_back())
    registry.register("fs_show_current", "Open current_dir in Explorer", RiskTier.SAFE, lambda _a: nav.show_current())
    registry.register("fs_mkdir", "Create folder inside current_dir", RiskTier.STATE_CHANGING,
                      lambda a: nav.create_folder(str(a.get("name", ""))), arg_keys=("name",))
    registry.register("fs_open_vscode", "Open file or folder inside VS Code", RiskTier.SAFE,
                      lambda a: nav.open_in_vscode(str(a.get("target", ""))), arg_keys=("target",))
    registry.register("fs_find", "Search indexed files via SQLite FTS5", RiskTier.SAFE,
                      lambda a: nav.find_file(str(a.get("query", ""))), arg_keys=("query",))

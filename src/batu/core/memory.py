"""Built-in SQLite + FTS5 local memory: autocorrect learning, aliases, file index & audit logs."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ActionLogEntry:
    ts: float
    tool: str
    risk_tier: str
    args_json: str
    ok: bool
    message: str


class MemoryStore:
    """Thread-safe local SQLite store with WAL mode and FTS5 file search."""

    _SKIP_DIRS = frozenset((".git", "__pycache__", "node_modules", ".venv", "venv", "$recycle.bin"))

    def __init__(self, db_path: Path | str) -> None:
        self._raw_path = str(db_path)
        self._lock = threading.RLock()
        if self._raw_path != ":memory:":
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._raw_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._raw_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS corrections (
                    wrong TEXT PRIMARY KEY,
                    right TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aliases (
                    alias TEXT PRIMARY KEY,
                    target TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS action_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    tool TEXT NOT NULL,
                    risk_tier TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS routines (
                    name TEXT PRIMARY KEY,
                    steps_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            try:
                cur.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5("
                    "path UNINDEXED, name, ext, folder, tokenize='unicode61')"
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS files_fallback ("
                    "path TEXT PRIMARY KEY, name TEXT NOT NULL, ext TEXT NOT NULL, folder TEXT NOT NULL)"
                )
                self._fts_enabled = False
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- Autocorrect personal dictionary --
    def add_correction(self, wrong: str, right: str) -> None:
        w = wrong.strip().lower()
        r = right.strip()
        if not w or not r:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO corrections(wrong, right, hits, updated_at) VALUES (?, ?, 0, ?) "
                "ON CONFLICT(wrong) DO UPDATE SET right=excluded.right, updated_at=excluded.updated_at",
                (w, r, time.time()),
            )
            self._conn.commit()

    def remove_correction(self, wrong: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM corrections WHERE wrong = ?", (wrong.strip().lower(),))
            self._conn.commit()

    def get_corrections(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT wrong, right FROM corrections").fetchall()
            return {str(r["wrong"]): str(r["right"]) for r in rows}

    def apply_corrections(self, text: str) -> str:
        """Apply learned phrase/word replacements cleanly with word-boundary precision."""
        if not text:
            return text
        pairs = self.get_corrections()
        if not pairs:
            return text
        ordered = sorted(pairs.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        out = text
        applied: list[str] = []
        for wrong, right in ordered:
            pat = re.compile(rf"(?<!\w){re.escape(wrong)}(?!\w)", re.IGNORECASE)
            new_out, n = pat.subn(right, out)
            if n > 0:
                out = new_out
                applied.append(wrong)
        if applied:
            with self._lock:
                for w in applied:
                    self._conn.execute("UPDATE corrections SET hits = hits + 1 WHERE wrong = ?", (w,))
                self._conn.commit()
        return out

    # -- App/command aliases --
    def set_alias(self, alias: str, target: str) -> None:
        a = alias.strip().lower()
        t = target.strip()
        if not a or not t:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO aliases(alias, target) VALUES (?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET target=excluded.target",
                (a, t),
            )
            self._conn.commit()

    def get_aliases(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT alias, target FROM aliases").fetchall()
            return {str(r["alias"]): str(r["target"]) for r in rows}

    # -- Saved voice routines --
    def save_routine(self, name: str, steps: Sequence[str]) -> None:
        key = " ".join(name.strip().lower().split())
        clean_steps = [str(s).strip() for s in steps if str(s).strip()]
        if not key or not clean_steps:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO routines(name, steps_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET steps_json=excluded.steps_json, updated_at=excluded.updated_at",
                (key, json.dumps(clean_steps, ensure_ascii=False), time.time()),
            )
            self._conn.commit()

    def get_routine(self, name: str) -> Optional[list[str]]:
        key = " ".join(name.strip().lower().split())
        with self._lock:
            row = self._conn.execute("SELECT steps_json FROM routines WHERE name = ?", (key,)).fetchone()
            if row is None:
                return None
            try:
                loaded = json.loads(str(row["steps_json"]))
                return [str(x) for x in loaded] if isinstance(loaded, list) else None
            except json.JSONDecodeError:
                return None

    def list_routines(self) -> dict[str, list[str]]:
        with self._lock:
            rows = self._conn.execute("SELECT name, steps_json FROM routines ORDER BY name").fetchall()
            out: dict[str, list[str]] = {}
            for r in rows:
                try:
                    loaded = json.loads(str(r["steps_json"]))
                    if isinstance(loaded, list):
                        out[str(r["name"])] = [str(x) for x in loaded]
                except json.JSONDecodeError:
                    continue
            return out

    def delete_routine(self, name: str) -> bool:
        key = " ".join(name.strip().lower().split())
        with self._lock:
            cur = self._conn.execute("DELETE FROM routines WHERE name = ?", (key,))
            self._conn.commit()
            return int(cur.rowcount or 0) > 0

    # -- Portable quick notes (travels in SQLite on flash drive) --
    def add_note(self, text: str) -> int:
        clean = text.strip()
        if not clean:
            return 0
        with self._lock:
            cur = self._conn.execute("INSERT INTO notes(ts, text) VALUES (?, ?)", (time.time(), clean))
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def list_notes(self, limit: int = 10) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text FROM notes ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return [f"#{int(r['id'])}: {str(r['text'])}" for r in rows]

    # -- Audit log --
    def log_action(self, tool: str, risk_tier: str, args: Mapping[str, Any], ok: bool, message: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO action_logs(ts, tool, risk_tier, args_json, ok, message) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), tool, risk_tier, json.dumps(dict(args), ensure_ascii=False), int(ok), message),
            )
            self._conn.commit()

    def recent_logs(self, limit: int = 20) -> list[ActionLogEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, tool, risk_tier, args_json, ok, message FROM action_logs ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [
                ActionLogEntry(
                    ts=float(r["ts"]),
                    tool=str(r["tool"]),
                    risk_tier=str(r["risk_tier"]),
                    args_json=str(r["args_json"]),
                    ok=bool(r["ok"]),
                    message=str(r["message"]),
                )
                for r in rows
            ]

    # -- SQLite FTS5 file index --
    def index_directories(self, roots: Sequence[Path], max_files: int = 5000) -> int:
        """Scan roots incrementally into local FTS5 index (skipped heavy vendor/git folders)."""
        rows: list[tuple[str, str, str, str]] = []
        seen: set[str] = set()
        for base in roots:
            resolved_base = Path(base).expanduser().resolve()
            if not resolved_base.is_dir():
                continue
            base_depth = len(resolved_base.parts)
            for cur_root, dirnames, filenames in os.walk(resolved_base):
                cur_p = Path(cur_root)
                if len(cur_p.parts) - base_depth >= 4:
                    dirnames[:] = []
                else:
                    dirnames[:] = [
                        d for d in dirnames
                        if d.lower() not in self._SKIP_DIRS and not d.startswith(".")
                    ]
                for fn in filenames:
                    fp = (cur_p / fn).resolve()
                    s_fp = str(fp)
                    if s_fp in seen:
                        continue
                    seen.add(s_fp)
                    rows.append((s_fp, fp.name, fp.suffix.lstrip(".").lower(), cur_p.name))
                    if len(rows) >= max_files:
                        break
                if len(rows) >= max_files:
                    break
            if len(rows) >= max_files:
                break

        with self._lock:
            table = "files_fts" if self._fts_enabled else "files_fallback"
            self._conn.execute(f"DELETE FROM {table}")
            self._conn.executemany(
                f"INSERT INTO {table}(path, name, ext, folder) VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_file(self, path: Path) -> None:
        fp = path.resolve()
        with self._lock:
            table = "files_fts" if self._fts_enabled else "files_fallback"
            self._conn.execute(f"DELETE FROM {table} WHERE path = ?", (str(fp),))
            self._conn.execute(
                f"INSERT INTO {table}(path, name, ext, folder) VALUES (?, ?, ?, ?)",
                (str(fp), fp.name, fp.suffix.lstrip(".").lower(), fp.parent.name),
            )
            self._conn.commit()

    def search_files(self, query: str, limit: int = 25) -> list[Path]:
        """Fast FTS5 filename/extension search."""
        tokens = [t for t in re.findall(r"[a-zA-Z0-9_.-]+", query.lower()) if t]
        if not tokens:
            return []
        with self._lock:
            if self._fts_enabled:
                fts_terms = " AND ".join(f'"{t.replace(chr(34), "")}"*' for t in tokens)
                try:
                    rows = self._conn.execute(
                        "SELECT path FROM files_fts WHERE files_fts MATCH ? LIMIT ?",
                        (fts_terms, max(1, int(limit))),
                    ).fetchall()
                    return [Path(str(r["path"])) for r in rows]
                except sqlite3.OperationalError:
                    pass
            like_clauses = " AND ".join("lower(name || ' ' || ext || ' ' || folder) LIKE ?" for _ in tokens)
            params: list[Any] = [f"%{t}%" for t in tokens] + [max(1, int(limit))]
            table = "files_fts" if self._fts_enabled else "files_fallback"
            rows = self._conn.execute(
                f"SELECT path FROM {table} WHERE {like_clauses} LIMIT ?",
                params,
            ).fetchall()
            return [Path(str(r["path"])) for r in rows]

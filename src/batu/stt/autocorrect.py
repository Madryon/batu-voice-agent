"""Offline SymSpell compound autocorrect + self-learning SQLite personal dictionary."""
from __future__ import annotations

import gc
import importlib.resources
import logging
import re
import threading
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ..core.memory import MemoryStore

_DEFAULT_WHITELIST = frozenset({
    "batu", "chrome", "brave", "vscode", "code", "github", "youtube", "google",
    "notepad", "explorer", "terminal", "powershell", "cmd", "osk", "calc",
    "git", "pytest", "python", "pip", "sqlite", "fts5", "onnx", "silero",
    "openwakeword", "symspell", "pycaw", "whisper", "ctrl", "alt", "win",
    "backspace", "py", "md", "json", "yaml", "db", "cli", "exe", "pc", "ram", "cpu",
})
_PROTECTED_RE = re.compile(r"^(?:https?://|www\.|--|[A-Za-z]:\\|/|.*\.\w{1,6}$|.*_.*|.*\d.*)$")


class AutocorrectPipeline:
    """Two-stage autocorrect: (1) SQLite learned pairs, (2) lazy SymSpell compound lookup."""

    def __init__(
        self,
        memory: Optional[MemoryStore] = None,
        whitelist: Iterable[str] = (),
        logger: Optional[logging.Logger] = None,
        use_bundled_dicts: bool = True,
    ) -> None:
        self._memory = memory
        self._log = logger or logging.getLogger(__name__)
        self._use_bundled = bool(use_bundled_dicts)
        self._lock = threading.Lock()
        self._sym: Optional[object] = None
        self._whitelist: set[str] = set(_DEFAULT_WHITELIST)
        for item in whitelist:
            for tok in re.findall(r"[A-Za-z0-9_.-]+", str(item).lower()):
                self._whitelist.add(tok)

    def _ensure_symspell(self) -> Optional[object]:
        if self._sym is not None:
            return self._sym
        try:
            from symspellpy import SymSpell
        except ImportError as exc:
            self._log.warning("symspellpy unavailable (%s); running replacements only.", exc)
            return None
        sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        if self._use_bundled:
            try:
                res_dir = importlib.resources.files("symspellpy")
                uni_path = Path(str(res_dir.joinpath("frequency_dictionary_en_82_765.txt")))
                bi_path = Path(str(res_dir.joinpath("frequency_bigramdictionary_en_243_342.txt")))
                if uni_path.is_file():
                    sym.load_dictionary(uni_path, term_index=0, count_index=1)
                if bi_path.is_file():
                    sym.load_bigram_dictionary(bi_path, term_index=0, count_index=2)
            except Exception as exc:
                self._log.warning("Could not load bundled SymSpell dictionaries: %s", exc)
        for term in self._whitelist:
            sym.create_dictionary_entry(term, 50000)
        if self._memory is not None:
            for target in self._memory.get_corrections().values():
                for tok in re.findall(r"[A-Za-z]{2,}", target):
                    sym.create_dictionary_entry(tok.lower(), 50000)
        self._sym = sym
        return sym

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._sym is not None

    def unload(self) -> None:
        """Unload SymSpell dictionaries from RAM during extended SLEEP idle."""
        with self._lock:
            if self._sym is None:
                return
            sym = self._sym
            self._sym = None
        del sym
        gc.collect()

    def add_whitelist_terms(self, terms: Sequence[str]) -> None:
        with self._lock:
            for t in terms:
                low = t.strip().lower()
                if low:
                    self._whitelist.add(low)
                    if self._sym is not None:
                        self._sym.create_dictionary_entry(low, 50000)  # type: ignore[attr-defined]

    def teach(self, wrong: str, right: str) -> None:
        """Persist custom spoken correction pair in SQLite and protect target words."""
        if self._memory is not None:
            self._memory.add_correction(wrong, right)
        tokens = re.findall(r"[A-Za-z]{2,}", right)
        self.add_whitelist_terms(tokens)

    def _is_protected(self, token: str) -> bool:
        stripped = token.strip(",.!?;:\"'()[]{}")
        if not stripped:
            return True
        low = stripped.lower()
        if low in self._whitelist:
            return True
        if self._memory is not None and low in {v.lower() for v in self._memory.get_corrections().values()}:
            return True
        # Mixed internal capitalization (e.g. OpenJarvis, GitHub) or code/path pattern
        if sum(1 for ch in stripped if ch.isupper()) >= 2 and not stripped.isupper():
            return True
        return bool(_PROTECTED_RE.match(stripped))

    def correct(self, text: str) -> str:
        """Apply SQLite user corrections first, then SymSpell compound correction cleanly."""
        if not text or not text.strip():
            return text
        stage1 = self._memory.apply_corrections(text) if self._memory is not None else text

        with self._lock:
            sym = self._ensure_symspell()
        if sym is None:
            return stage1

        tokens = stage1.split()
        out_tokens: list[str] = []
        prose_buf: list[str] = []

        def _flush_prose() -> None:
            if not prose_buf:
                return
            phrase = " ".join(prose_buf)
            prose_buf.clear()
            try:
                sug = sym.lookup_compound(  # type: ignore[attr-defined]
                    phrase,
                    max_edit_distance=2,
                    transfer_casing=True,
                    ignore_term_with_digits=True,
                )
                if sug:
                    out_tokens.extend(sug[0].term.split())
                    return
            except Exception:
                pass
            out_tokens.extend(phrase.split())

        for tok in tokens:
            if self._is_protected(tok):
                _flush_prose()
                out_tokens.append(tok)
            else:
                prose_buf.append(tok)
        _flush_prose()
        return " ".join(out_tokens)

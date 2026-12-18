"""Early pause speech detection, noisy-tag cleaning, and multilingual barge-in stop detection.

Adapted from audited walidboulanouar/freefall (MIT) audio/early.py & audio/utterance.py.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_NOISE_TAGS_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+")

_STOP_WORDS = frozenset({
    # English
    "stop", "stop it", "stop now", "stop that", "stop stop",
    "cancel", "cancel that", "cancel it", "abort", "halt",
    "never mind", "nevermind", "freeze",
    # Hindi (Romanized & Devanagari) & Hinglish
    "ruko", "ruk jao", "band karo", "bas", "bas karo", "chhod do", "mat karo",
    "रुको", "बंद करो", "रुक जाओ", "बस करो",
    # French / Spanish / German / Portuguese / Arabic
    "arrête", "arrete", "annule", "para", "pare", "cancela", "basta",
    "stopp", "abbrechen", "توقف", "وقف", "إلغاء",
})


def clean_transcript(text: str) -> str:
    """Strip non-speech tags ([BLANK_AUDIO], (coughing), *laughs*, ♪); '' if only noise remains."""
    words = _NOISE_TAGS_RE.sub(" ", text or "")
    if not any(unicodedata.category(ch)[0] in ("L", "N") for ch in words):
        return ""
    return " ".join(words.split())


def _normalize_stop(text: str) -> str:
    s = unicodedata.normalize("NFKD", (text or "").replace("’", "'").casefold())
    out_chars: list[str] = []
    for ch in s:
        if 0x0300 <= ord(ch) <= 0x036F:
            continue
        if unicodedata.category(ch)[0] == "P" and ch not in "'-":
            out_chars.append(" ")
        else:
            out_chars.append(ch)
    return " ".join("".join(out_chars).split()).strip(" '-")


def is_barge_stop(text: str) -> bool:
    """True only when the whole utterance is a stop/cancel barge-in word (not e.g. 'stop the timer')."""
    cleaned = clean_transcript(text)
    if not cleaned:
        return False
    return _normalize_stop(cleaned) in _STOP_WORDS


def chunk_dbfs(chunk_f32: np.ndarray) -> float:
    """Compute RMS level in dBFS for a float32 [-1, 1] chunk."""
    arr = np.asarray(chunk_f32, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms <= 1e-7:
        return -120.0
    return 20.0 * math.log10(rms)


@dataclass
class EarlyPauseStats:
    triggers: int = 0
    invalidations: int = 0


@dataclass
class EarlyPauseDetector:
    """Tracks adaptive noise floor and 250 ms post-speech pause for early STT/UI feedback."""

    sample_rate: int = 16000
    pause_ms: int = 250
    margin_db: float = 12.0
    min_db: float = -45.0
    after_margin_db: float = 6.0
    after_min_db: float = -52.0
    noise_db: float = -60.0
    stats: EarlyPauseStats = field(default_factory=EarlyPauseStats)
    _heard: bool = False
    _silent_samples: int = 0
    _snap_len: Optional[int] = None
    _triggered_snapshot: Optional[int] = None

    def reset(self) -> None:
        self._heard = False
        self._silent_samples = 0
        self._snap_len = None
        self._triggered_snapshot = None

    def _classify(self, chunk_f32: np.ndarray) -> str:
        db = chunk_dbfs(chunk_f32)
        if db > max(self.min_db, self.noise_db + self.margin_db):
            return "voice"
        sound = db > max(self.after_min_db, self.noise_db + self.after_margin_db)
        if not self._heard or not sound:
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
        return "sound" if sound else "quiet"

    def accept_chunk(self, chunk_f32: np.ndarray, total_samples: int) -> Optional[int]:
        """Feed one float32 chunk; returns sample count when an early pause snapshot becomes ready."""
        level = self._classify(chunk_f32)
        if level == "voice":
            self._heard = True
            self._silent_samples = 0
            if self._triggered_snapshot is not None:
                self._triggered_snapshot = None
                self.stats.invalidations += 1
            return None

        if level == "sound":
            self._silent_samples = 0
            if self._triggered_snapshot is not None:
                self._triggered_snapshot = None
                self.stats.invalidations += 1
            return None

        # quiet
        if not self._heard:
            return None
        if self._silent_samples == 0:
            self._snap_len = max(0, int(total_samples) - int(chunk_f32.size))
        self._silent_samples += int(chunk_f32.size)
        need = int(self.sample_rate * self.pause_ms / 1000)
        if self._triggered_snapshot is None and self._silent_samples >= need and self._snap_len is not None:
            self._triggered_snapshot = self._snap_len
            self.stats.triggers += 1
            return self._triggered_snapshot
        return None

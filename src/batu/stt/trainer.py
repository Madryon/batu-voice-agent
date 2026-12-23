"""Offline personal voice calibration & SQLite correction adaptation trainer.

While faster-whisper INT8 weights are static without GPU fine-tuning, adapting mic
noise floor + teaching personal Whisper mishears into SQLite MemoryStore & hotwords
eliminates recurring accent errors without PyTorch.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from ..core.memory import MemoryStore
from .autocorrect import AutocorrectPipeline
from .fumble_recovery import apply_voice_phonetics

DEFAULT_TRAINING_PHRASES: tuple[str, ...] = (
    "hey batu",
    "open youtube",
    "open chrome",
    "open brave",
    "open gemini",
    "open whatsapp",
    "new tab",
    "open new tab",
    "close tab",
    "next tab",
    "search on youtube",
    "backspace",
    "backspace word",
    "backspace 3 words",
    "delete",
    "delete word",
    "delete all",
    "enter",
    "type hello i am a developer",
    "shut down pc",
    "1828",
)


def measure_noise_floor_rms(samples: np.ndarray, *, min_floor: float = 0.00015, max_floor: float = 0.02) -> float:
    """Measure room ambient noise RMS (with headroom factor) from a silent calibration clip."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return min_floor
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    calibrated = rms * 1.45
    return max(min_floor, min(max_floor, calibrated))


@dataclass(frozen=True)
class PhraseAdaptationResult:
    target: str
    heard: str
    learned: bool


class VoiceAdaptationTrainer:
    """Adapts Batu to a user's microphone noise floor, pronunciation, and personal vocabulary."""

    def __init__(
        self,
        memory: MemoryStore,
        autocorrect: Optional[AutocorrectPipeline] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._memory = memory
        self._autocorrect = autocorrect or AutocorrectPipeline(memory=memory, use_bundled_dicts=False)
        self._log = logger or logging.getLogger(__name__)

    def adapt_phrase(self, target_phrase: str, heard_text: str) -> PhraseAdaptationResult:
        """Compare Whisper transcript against known target phrase and learn mismatches in SQLite."""
        target = " ".join(target_phrase.strip().split())
        raw_heard = " ".join(heard_text.strip().split())
        heard_norm = apply_voice_phonetics(raw_heard).lower().strip(" .!?,")
        target_norm = target.lower().strip(" .!?,")

        if not raw_heard or not target_norm:
            return PhraseAdaptationResult(target=target, heard=raw_heard, learned=False)

        self._autocorrect.add_whitelist_terms([w for w in target_norm.split() if len(w) >= 2])

        if heard_norm != target_norm:
            # Teach raw Whisper form -> canonical target so command & dictation both adapt immediately
            self._autocorrect.teach(raw_heard.lower().strip(" .!?,"), target)
            if heard_norm and heard_norm != raw_heard.lower().strip(" .!?,"):
                self._autocorrect.teach(heard_norm, target)
            self._log.info("Voice trainer learned '%s' -> '%s'", raw_heard, target)
            return PhraseAdaptationResult(target=target, heard=raw_heard, learned=True)

        return PhraseAdaptationResult(target=target, heard=raw_heard, learned=False)

    def save_noise_floor(self, floor_rms: float) -> None:
        self._memory.set_alias("__mic_noise_floor__", f"{float(floor_rms):.6f}")

    def load_noise_floor(self, default: float = 0.00010) -> float:
        raw = self._memory.get_aliases().get("__mic_noise_floor__")
        if not raw:
            return default
        try:
            return max(0.00005, min(0.02, float(raw)))
        except ValueError:
            return default

    def seed_common_repairs(self) -> int:
        """Seed log-verified mishears into SQLite so Whisper hotwords & corrections adapt immediately."""
        pairs = (
            ("new dev", "new tab"),
            ("new stamp", "new tab"),
            ("new dab", "new tab"),
            ("new dad", "new tab"),
            ("new tap", "new tab"),
            ("close dab", "close tab"),
            ("close dev", "close tab"),
            ("close gem", "close tab"),
            ("close breathe", "close brave"),
            ("open you do", "open youtube"),
        )
        existing = self._memory.get_corrections()
        added = 0
        for wrong, right in pairs:
            if wrong not in existing:
                self._autocorrect.teach(wrong, right)
                added += 1
        self._autocorrect.add_whitelist_terms(("new", "tab", "close", "youtube", "brave", "gemini"))
        return added

    def run_session(
        self,
        listen_fn: Callable[[str], str],
        phrases: Sequence[str] = DEFAULT_TRAINING_PHRASES,
        on_step: Optional[Callable[[PhraseAdaptationResult], None]] = None,
    ) -> list[PhraseAdaptationResult]:
        """Run interactive or mocked phrase-by-phrase voice adaptation cleanly."""
        results: list[PhraseAdaptationResult] = []
        for phrase in phrases:
            heard = listen_fn(phrase)
            if heard.strip().lower() in ("skip", ""):
                continue
            if heard.strip().lower() in ("quit", "exit", "stop training"):
                break
            res = self.adapt_phrase(phrase, heard)
            results.append(res)
            if on_step is not None:
                on_step(res)
        return results

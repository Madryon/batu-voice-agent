"""Lazy-loaded CPU INT8 faster-whisper engine with thermal caps and auto-unload."""
from __future__ import annotations

import gc
import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..config import HardwareConfig, STTConfig

_PHANTOM_EXACT = frozenset({
    "thank you for watching",
    "thanks for watching",
    "thank you very much for watching",
    "please subscribe",
    "like and subscribe",
    "subscribe",
    "subscribe to my channel",
    "thanks for listening",
    "see you in the next video",
    "and see you in the next video",
    "subtitles by",
    "amara.org",
    "bye",
    "thank you",
    "thanks",
    "you",
    "silence",
    "uh",
    "um",
})
_REPEAT_LOOP_RE = re.compile(
    r"\b(\w+)\b(?:\s+\1){3,}|\b(\w+\s+\w+(?:\s+\w+)?)\b(?:\s+\2){2,}",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TranscriptResult:
    """Result from one offline Whisper INT8 decode."""
    text: str
    filtered_reason: str = ""
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    duration_s: float = 0.0


def is_hallucination(text: str, segments: Sequence[Any], no_speech_prob_max: float = 0.70) -> str:
    """Return a non-empty filter reason when Whisper output is silence/phantom noise."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not cleaned:
        return "empty"
    if cleaned in _PHANTOM_EXACT:
        return f"phantom:{cleaned}"
    if _REPEAT_LOOP_RE.search(cleaned):
        return "repeat_loop"
    words = cleaned.split()
    if len(words) >= 8 and len(set(words)) <= 2:
        return "low_diversity"
    for seg in segments:
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if nsp > no_speech_prob_max:
            return f"no_speech_prob:{nsp:.2f}"
    return ""


class WhisperInt8Engine:
    """Lazy-loading CTranslate2 INT8 Whisper engine with thermal caps and idle unload."""

    def __init__(
        self,
        models_dir: Path,
        model_name: str,
        stt_cfg: STTConfig,
        hw_cfg: HardwareConfig,
        auto_unload_s: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        model_factory: Optional[Callable[..., Any]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model_dir = Path(models_dir) / model_name
        self._model_name = model_name
        self._stt = stt_cfg
        self._hw = hw_cfg
        self._auto_unload_s = float(auto_unload_s if auto_unload_s is not None else stt_cfg.auto_unload_s)
        self._log = logger or logging.getLogger(__name__)
        self._factory = model_factory
        self._time = time_fn
        self._lock = threading.Lock()
        self._model: Any = None
        self._last_used = 0.0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if self._factory is not None:
            self._model = self._factory(
                str(self._model_dir),
                device="cpu",
                compute_type=self._stt.compute_type,
                cpu_threads=self._hw.cpu_threads,
                num_workers=self._hw.num_workers,
                local_files_only=self._stt.local_files_only,
            )
            self._last_used = self._time()
            return self._model
        if self._stt.local_files_only and not (self._model_dir / "model.bin").is_file():
            raise FileNotFoundError(
                f"Offline model missing at {self._model_dir}. Run `python scripts/download_models.py` first."
            )
        from faster_whisper import WhisperModel
        self._log.info("Loading INT8 Whisper model '%s' (cpu_threads=%d)...", self._model_name, self._hw.cpu_threads)
        self._model = WhisperModel(
            str(self._model_dir),
            device="cpu",
            compute_type=self._stt.compute_type,
            cpu_threads=self._hw.cpu_threads,
            num_workers=self._hw.num_workers,
            local_files_only=self._stt.local_files_only,
        )
        self._last_used = self._time()
        return self._model

    def transcribe(self, audio_f32: np.ndarray, extra_hotwords: Sequence[str] = ()) -> TranscriptResult:
        """Transcribe 16 kHz float32 audio array synchronously under thermal lock."""
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TranscriptResult("", filtered_reason="empty")
        prompt = self._stt.initial_prompt
        hotword_list = list(dict.fromkeys(str(w).strip() for w in extra_hotwords if str(w).strip()))
        if hotword_list:
            prompt = f"{prompt}, {', '.join(hotword_list[:20])}" if prompt else ", ".join(hotword_list[:20])

        t0 = self._time()
        with self._lock:
            model = self._ensure_loaded()
            self._last_used = self._time()
            tx_kwargs: dict[str, Any] = {
                "beam_size": self._stt.beam_size,
                "condition_on_previous_text": self._stt.condition_on_previous_text,
                "initial_prompt": prompt or None,
                "vad_filter": False,
                "without_timestamps": True,
            }
            if hotword_list:
                tx_kwargs["hotwords"] = " ".join(hotword_list[:24])
            if self._model_name.endswith(".en"):
                tx_kwargs["language"] = "en"
            try:
                segs_iter, _info = model.transcribe(arr, **tx_kwargs)
            except TypeError:
                tx_kwargs.pop("hotwords", None)
                tx_kwargs.pop("without_timestamps", None)
                tx_kwargs.pop("language", None)
                segs_iter, _info = model.transcribe(arr, **tx_kwargs)
            segs = list(segs_iter)
            self._last_used = self._time()

        text = " ".join(str(getattr(s, "text", "")).strip() for s in segs).strip()
        reason = is_hallucination(text, segs, no_speech_prob_max=self._stt.no_speech_prob_max)
        avg_lp = sum(float(getattr(s, "avg_logprob", 0.0) or 0.0) for s in segs) / max(1, len(segs))
        max_nsp = max((float(getattr(s, "no_speech_prob", 0.0) or 0.0) for s in segs), default=0.0)
        elapsed = max(0.0, self._time() - t0)
        if reason:
            return TranscriptResult("", filtered_reason=reason, avg_logprob=avg_lp,
                                    no_speech_prob=max_nsp, duration_s=elapsed)
        return TranscriptResult(text, filtered_reason="", avg_logprob=avg_lp,
                                no_speech_prob=max_nsp, duration_s=elapsed)

    def unload(self) -> bool:
        """Release Whisper CTranslate2 weights from RAM immediately."""
        with self._lock:
            if self._model is None:
                return False
            model = self._model
            self._model = None
        del model
        gc.collect()
        self._log.info("Unloaded STT model '%s' to save RAM.", self._model_name)
        return True

    def unload_if_idle(self) -> bool:
        """Unload model automatically after inactivity period."""
        with self._lock:
            if self._model is None:
                return False
            idle = self._time() - self._last_used
            if idle < self._auto_unload_s:
                return False
        return self.unload()

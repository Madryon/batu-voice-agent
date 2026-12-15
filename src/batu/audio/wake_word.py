"""ONNX openWakeWord passive wake detector + optional Windows media playback guard."""
from __future__ import annotations

import logging
import platform
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..config import WakeWordConfig


class MediaPlaybackGuard:
    """Detect active speaker media playback on Windows (pycaw optional) or manual pause."""

    def __init__(self, use_pycaw: bool = True, pause_during_media: bool = True, peak_threshold: float = 0.008) -> None:
        self._use_pycaw = bool(use_pycaw)
        self._pause_during_media = bool(pause_during_media)
        self._peak_threshold = float(peak_threshold)
        self.manual_pause = False

    def set_pause_during_media(self, enabled: bool) -> None:
        self._pause_during_media = bool(enabled)

    def set_manual_pause(self, paused: bool) -> None:
        self.manual_pause = bool(paused)

    def is_media_playing(self) -> bool:
        """Return True if user paused or non-system Windows audio session is actively outputting sound."""
        if self.manual_pause:
            return True
        if not self._pause_during_media or not self._use_pycaw or platform.system() != "Windows":
            return False
        try:
            from pycaw.pycaw import AudioUtilities, IAudioMeterInformation
            sessions = AudioUtilities.GetAllSessions()
            for session in sessions:
                if session.Process is None or session.State != 1:
                    continue
                pname = str(session.Process.name() or "").lower()
                if pname in ("python.exe", "pythonw.exe"):
                    continue
                meter = session._ctl.QueryInterface(IAudioMeterInformation)
                if float(meter.GetPeakValue()) >= self._peak_threshold:
                    return True
        except Exception:
            return False
        return False


class WakeWordDetector:
    """Low-RAM passive openWakeWord gate strictly using ONNX inference_framework='onnx'."""

    def __init__(
        self,
        cfg: WakeWordConfig,
        models_dir: Path,
        media_guard: Optional[MediaPlaybackGuard] = None,
        logger: Optional[logging.Logger] = None,
        model_factory: Optional[Callable[..., Any]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._models_dir = models_dir
        self._guard = media_guard
        self._log = logger or logging.getLogger(__name__)
        self._time = time_fn
        self._buf = np.empty(0, dtype=np.int16)
        self._last_trigger = 0.0
        self._model: Any = None
        self.available = False
        self._load(model_factory)

    def _load(self, model_factory: Optional[Callable[..., Any]]) -> None:
        if not self._cfg.enabled:
            return
        ww_dir = self._models_dir / "wakeword"
        model_path = ww_dir / self._cfg.model_name
        if not model_path.is_file():
            cands = sorted(ww_dir.glob("*.onnx")) if ww_dir.is_dir() else []
            cands = [p for p in cands if p.name not in ("melspectrogram.onnx", "embedding_model.onnx")]
            phrase_key = self._cfg.phrase.strip().lower().replace(" ", "_")
            matching = [p for p in cands if phrase_key and phrase_key in p.stem.lower()]
            if matching:
                model_path = matching[0]
            elif model_factory is not None and cands:
                model_path = cands[0]
            elif model_factory is None:
                return
        try:
            if model_factory is not None:
                self._model = model_factory(model_path)
            else:
                from openwakeword.model import Model as OWWModel
                melspec = ww_dir / "melspectrogram.onnx"
                embed = ww_dir / "embedding_model.onnx"
                kwargs: dict[str, Any] = {
                    "wakeword_models": [str(model_path)],
                    "inference_framework": "onnx",
                }
                if melspec.is_file():
                    kwargs["melspec_model_path"] = str(melspec)
                if embed.is_file():
                    kwargs["embedding_model_path"] = str(embed)
                self._model = OWWModel(**kwargs)
            self.available = True
        except Exception as exc:
            self._log.info("openWakeWord ONNX unavailable: %s", exc)
            self.available = False

    def reset(self) -> None:
        self._buf = np.empty(0, dtype=np.int16)
        if self._model is not None and hasattr(self._model, "reset"):
            try:
                self._model.reset()
            except Exception:
                pass

    def accept_chunk(self, chunk_f32: np.ndarray) -> bool:
        """Feed float32 16 kHz samples; return True on wake detection with cooldown & media guard."""
        if not self.available or self._model is None:
            return False
        if self._guard is not None and self._guard.is_media_playing():
            return False
        pcm = np.clip(np.asarray(chunk_f32, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16)
        self._buf = np.concatenate((self._buf, pcm)) if self._buf.size else pcm
        frame_n = max(320, int(self._cfg.frame_samples))
        triggered = False
        while self._buf.size >= frame_n:
            frame = self._buf[:frame_n]
            self._buf = self._buf[frame_n:]
            preds = self._model.predict(frame) or {}
            if any(float(score) >= self._cfg.threshold for score in preds.values()):
                now = self._time()
                if (now - self._last_trigger) >= self._cfg.cooldown_s:
                    self._last_trigger = now
                    triggered = True
        return triggered

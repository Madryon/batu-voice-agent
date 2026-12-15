"""Silero ONNX VAD (zero PyTorch) and 400 ms deque pre-roll speech segmenter."""
from __future__ import annotations

import logging
import math
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


class SileroOnnxVAD:
    """Silero VAD running purely on ONNX Runtime with strict CPU thread caps."""

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.30,
        whisper_threshold: float = 0.22,
        sample_rate: int = 16000,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        logger: Optional[logging.Logger] = None,
        session_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._path = Path(model_path)
        self._normal_thresh = float(threshold)
        self._whisper_thresh = float(whisper_threshold)
        self._whisper_mode = False
        self._sr = int(sample_rate)
        self._log = logger or logging.getLogger(__name__)
        self._sess: Any = None
        self._input_names: set[str] = set()
        self._needs_ctx = False
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)
        self.available = False
        self._init_session(intra_op_threads, inter_op_threads, session_factory)

    def _configure_shapes(self) -> None:
        meta = {i.name: getattr(i, "shape", ()) or () for i in self._sess.get_inputs()}
        self._input_names = set(meta)
        in_shape = meta.get("input", ())
        in_cols = in_shape[-1] if len(in_shape) >= 2 and isinstance(in_shape[-1], int) else 0
        self._needs_ctx = ("state" in self._input_names) or (in_cols == 576)

        def _alloc(name: str, fallback: tuple[int, ...]) -> np.ndarray:
            raw = meta.get(name)
            if not raw:
                return np.zeros(fallback, dtype=np.float32)
            dims = tuple(int(d) if isinstance(d, int) and d > 0 else 1 for d in raw)
            return np.zeros(dims, dtype=np.float32)

        self._state = _alloc("state", (2, 1, 128))
        self._h = _alloc("h", (2, 1, 64))
        self._c = _alloc("c", (2, 1, 64))

    def _init_session(
        self,
        intra_op_threads: int,
        inter_op_threads: int,
        session_factory: Optional[Callable[..., Any]],
    ) -> None:
        if session_factory is not None:
            self._sess = session_factory(self._path)
            self._configure_shapes()
            self.available = True
            return
        if not self._path.is_file():
            self._log.info("Silero ONNX model missing at %s; using fallback RMS gate.", self._path)
            return
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(intra_op_threads))
            opts.inter_op_num_threads = max(1, int(inter_op_threads))
            self._sess = ort.InferenceSession(str(self._path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._configure_shapes()
            self.available = True
        except Exception as exc:
            self._log.warning("Silero ONNX init failed (%s); using RMS fallback.", exc)
            self.available = False

    @property
    def active_threshold(self) -> float:
        return self._whisper_thresh if self._whisper_mode else self._normal_thresh

    def set_whisper_mode(self, enabled: bool) -> None:
        """Lower VAD threshold (0.30 -> 0.22) for very quiet speech."""
        self._whisper_mode = bool(enabled)

    def reset(self) -> None:
        self._state.fill(0.0)
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._ctx.fill(0.0)

    def speech_prob(self, chunk_f32: np.ndarray) -> float:
        """Compute speech probability [0, 1] for one 512-sample 16 kHz frame (Silero v4/v5/v6)."""
        x = np.asarray(chunk_f32, dtype=np.float32).reshape(1, -1)
        if not self.available or self._sess is None:
            rms = float(np.sqrt(np.mean(np.square(x))))
            return min(1.0, rms / 0.03)
        x_in = np.concatenate((self._ctx, x), axis=1) if (self._needs_ctx and x.shape[1] == 512) else x
        feed: dict[str, Any] = {"input": x_in}
        if "sr" in self._input_names:
            feed["sr"] = np.array(self._sr, dtype=np.int64)
        if "state" in self._input_names:
            feed["state"] = self._state
            outs = self._sess.run(None, feed)
            prob = float(np.asarray(outs[0]).reshape(-1)[0])
            if len(outs) > 1:
                self._state = np.asarray(outs[1], dtype=np.float32)
        else:
            feed["h"] = self._h
            feed["c"] = self._c
            outs = self._sess.run(None, feed)
            prob = float(np.asarray(outs[0]).reshape(-1)[0])
            if len(outs) >= 3:
                self._h = np.asarray(outs[1], dtype=np.float32)
                self._c = np.asarray(outs[2], dtype=np.float32)
        if self._needs_ctx and x.shape[1] >= 64:
            self._ctx = x[:, -64:]
        return prob

    def is_speech(self, chunk_f32: np.ndarray) -> tuple[bool, float]:
        prob = self.speech_prob(chunk_f32)
        return (prob >= self.active_threshold), prob


class SpeechSegmenter:
    """Segments speech chunks with a 400 ms deque pre-roll ring buffer."""

    def __init__(
        self,
        vad: Any,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        preroll_ms: int = 400,
        silence_ms: int = 550,
        min_speech_ms: int = 192,
        max_utterance_s: float = 15.0,
    ) -> None:
        self._vad = vad
        frame_ms = (chunk_samples / max(1, sample_rate)) * 1000.0
        self._preroll_frames = max(1, int(math.ceil(preroll_ms / frame_ms)))
        self._silence_frames = max(1, int(math.ceil(silence_ms / frame_ms)))
        self._min_frames = max(1, int(math.ceil(min_speech_ms / frame_ms)))
        self._max_frames = max(self._min_frames, int(math.ceil((max_utterance_s * 1000.0) / frame_ms)))
        self._ring: deque[np.ndarray] = deque(maxlen=self._preroll_frames)
        self._active: list[np.ndarray] = []
        self._speech_frames = 0
        self._silent_frames = 0
        self._triggered = False

    def reset(self) -> None:
        self._ring.clear()
        self._active.clear()
        self._speech_frames = 0
        self._silent_frames = 0
        self._triggered = False
        if hasattr(self._vad, "reset"):
            self._vad.reset()

    def accept_chunk(self, chunk_f32: np.ndarray) -> Optional[np.ndarray]:
        """Push one frame; return complete float32 utterance array when speech ends."""
        chunk = np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        voiced, _ = self._vad.is_speech(chunk)
        if not self._triggered:
            self._ring.append(chunk)
            if voiced:
                self._triggered = True
                self._active = list(self._ring)
                self._ring.clear()
                self._speech_frames = 1
                self._silent_frames = 0
            return None

        self._active.append(chunk)
        if voiced:
            self._speech_frames += 1
            self._silent_frames = 0
        else:
            self._silent_frames += 1

        if self._silent_frames >= self._silence_frames or len(self._active) >= self._max_frames:
            utterance = np.concatenate(self._active) if self._speech_frames >= self._min_frames else None
            self.reset()
            return utterance
        return None

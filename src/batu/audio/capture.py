"""16 kHz mono audio stream, 90 Hz IIR high-pass filter, and tanh soft-limiter AGC."""
from __future__ import annotations

import logging
import math
import queue
import threading
from typing import Any, Iterator, Optional

import numpy as np

from ..config import AudioConfig


class HighPassFilter:
    """1st-order IIR high-pass filter removing laptop fan and AC hum (~90 Hz)."""

    def __init__(self, cutoff_hz: float = 90.0, sample_rate: int = 16000) -> None:
        self._alpha = 1.0 / (1.0 + 2.0 * math.pi * max(10.0, cutoff_hz) / max(1, sample_rate))
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Filter a 1-D float32 audio chunk in-order cleanly."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        out = np.empty_like(x)
        a, px, py = self._alpha, self._prev_x, self._prev_y
        for i, xi in enumerate(x.tolist()):
            py = a * (py + xi - px)
            px = xi
            out[i] = py
        self._prev_x, self._prev_y = px, py
        return out


def rms_soft_limit_agc(
    chunk: np.ndarray,
    target_rms: float = 0.12,
    max_gain: float = 14.0,
    noise_floor_rms: float = 0.00010,
) -> np.ndarray:
    """Amplify whispered/quiet speech via RMS AGC capped with np.tanh soft limiting."""
    x = np.asarray(chunk, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(np.square(x))))
    if rms < noise_floor_rms:
        return x
    gain = min(max(1.0, float(max_gain)), float(target_rms) / max(rms, 1e-6))
    if gain <= 1.02:
        return np.tanh(x).astype(np.float32)
    amplified = x * gain
    # Smooth tanh soft limiter keeps peaks safely in (-1.0, 1.0) without square clipping
    return np.tanh(amplified).astype(np.float32)


class AudioCaptureStream:
    """Event-driven sounddevice InputStream (no busy-wait, lazy import for CI safety)."""

    def __init__(self, cfg: AudioConfig, logger: Optional[logging.Logger] = None) -> None:
        self._cfg = cfg
        self._log = logger or logging.getLogger(__name__)
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max(8, cfg.queue_maxsize))
        self._hpf = HighPassFilter(cfg.highpass_hz, cfg.sample_rate)
        self._whisper_mode = False
        self._stream: Any = None
        self._native_rate = cfg.sample_rate
        self._noise_floor_rms = 0.00010
        self._lock = threading.Lock()
        self.device_name = "default"

    @property
    def noise_floor_rms(self) -> float:
        return self._noise_floor_rms

    def set_noise_floor(self, floor_rms: float) -> None:
        with self._lock:
            self._noise_floor_rms = max(0.00005, min(0.02, float(floor_rms)))

    @property
    def whisper_mode(self) -> bool:
        return self._whisper_mode

    def set_whisper_mode(self, enabled: bool) -> None:
        """Raise AGC max gain for very soft / whispered speech."""
        with self._lock:
            self._whisper_mode = bool(enabled)

    def current_max_gain(self) -> float:
        return self._cfg.whisper_max_gain if self._whisper_mode else self._cfg.normal_max_gain

    def preprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Remove DC bias, apply 90 Hz HPF, and dynamic RMS soft-limiter AGC."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            arr = arr - float(np.mean(arr))
        filtered = self._hpf.process(arr)
        return rms_soft_limit_agc(
            filtered,
            target_rms=self._cfg.target_rms,
            max_gain=self.current_max_gain(),
            noise_floor_rms=self._noise_floor_rms,
        )

    def _enqueue_raw(self, raw: np.ndarray) -> None:
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if self._native_rate != self._cfg.sample_rate and arr.size > 0:
            new_len = max(1, int(round(arr.size * self._cfg.sample_rate / self._native_rate)))
            arr = np.interp(
                np.linspace(0.0, arr.size - 1, new_len, dtype=np.float32),
                np.arange(arr.size, dtype=np.float32),
                arr,
            ).astype(np.float32)
        if self._q.full():
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._q.put_nowait(arr)
        except queue.Full:
            pass

    def start(self) -> None:
        """Open sounddevice InputStream (falling back cleanly to device default sample rate)."""
        if self._stream is not None:
            return
        import sounddevice as sd

        dev_info = sd.query_devices(None, "input")
        self.device_name = str(dev_info.get("name", "Microphone"))
        rates = [self._cfg.sample_rate]
        default_sr = int(dev_info.get("default_samplerate", 0) or 0)
        if default_sr and default_sr not in rates:
            rates.append(default_sr)
        max_ch = max(1, int(dev_info.get("max_input_channels", 1) or 1))
        ch_choices = [self._cfg.channels] if min(2, max_ch) == self._cfg.channels else [self._cfg.channels, min(2, max_ch)]

        def _callback(indata: np.ndarray, _frames: int, _time_info: Any, status: Any) -> None:
            if status:
                self._log.debug("Audio status: %s", status)
            mono = indata.mean(axis=1) if (indata.ndim > 1 and indata.shape[1] > 1) else (
                indata[:, 0] if indata.ndim > 1 else indata
            )
            self._enqueue_raw(mono.copy())

        last_exc: Optional[Exception] = None
        for rate in rates:
            blocksize = max(1, int(round(self._cfg.chunk_samples * rate / self._cfg.sample_rate)))
            for ch in ch_choices:
                try:
                    stream = sd.InputStream(
                        samplerate=rate,
                        channels=ch,
                        dtype="float32",
                        blocksize=blocksize,
                        callback=_callback,
                    )
                    stream.start()
                    self._native_rate = rate
                    self._stream = stream
                    return
                except Exception as exc:
                    last_exc = exc
        raise RuntimeError(
            f"Unable to open microphone '{self.device_name}': {last_exc}. "
            "On Windows, verify Settings -> Privacy & security -> Microphone -> 'Let desktop apps access your microphone' is ON."
        )

    def read_chunks(self, stop_event: threading.Event, timeout: float = 0.3) -> Iterator[np.ndarray]:
        """Yield preprocessed 16 kHz float32 chunks via blocking Queue.get (zero CPU spin)."""
        buf = np.empty(0, dtype=np.float32)
        chunk_n = self._cfg.chunk_samples
        while not stop_event.is_set():
            try:
                raw = self._q.get(timeout=timeout)
            except queue.Empty:
                continue
            buf = np.concatenate((buf, raw)) if buf.size else raw
            while buf.size >= chunk_n and not stop_event.is_set():
                piece = buf[:chunk_n]
                buf = buf[chunk_n:]
                yield self.preprocess_chunk(piece)

    def flush(self) -> None:
        """Discard stale queued frames after a handled command."""
        self._hpf.reset()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        """Close audio stream cleanly."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self.flush()

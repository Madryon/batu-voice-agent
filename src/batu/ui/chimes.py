"""Zero-dependency procedural WAV chimes & low-RAM offline Windows SAPI speech feedback."""
from __future__ import annotations

import array
import io
import logging
import math
import platform
import queue
import shutil
import subprocess
import threading
import time
import wave
from typing import Any, Callable, Mapping, Optional, Sequence


def synthesize_tone_wav(notes: Sequence[tuple[float, int]], sample_rate: int = 16000) -> bytes:
    """Synthesize a smooth mono 16-bit PCM WAV chime in memory."""
    pcm = array.array("h")
    for freq_hz, duration_ms in notes:
        n = max(1, int(sample_rate * max(10, duration_ms) / 1000))
        fade = max(1, min(n // 4, int(sample_rate * 0.01)))
        for i in range(n):
            env = min(1.0, i / fade, (n - 1 - i) / fade) if n > 2 else 1.0
            sample = int(7500 * env * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            pcm.append(max(-32767, min(32767, sample)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class ChimePlayer:
    """Instant non-blocking WAV chime feedback replacing heavy TTS engines."""

    _SPECS: Mapping[str, tuple[tuple[float, int], ...]] = {
        "wake": ((784.0, 28), (1046.5, 32)),
        "confirm": ((880.0, 40), (1174.7, 45)),
        "done": ((880.0, 45),),
        "dictation_on": ((987.8, 50),),
        "dictation_off": ((659.3, 50),),
        "sleep": ((587.3, 28), (440.0, 32)),
        "error": ((330.0, 60),),
    }

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._is_win = platform.system() == "Windows"
        self._cache: dict[str, bytes] = {
            name: synthesize_tone_wav(notes) for name, notes in self._SPECS.items()
        }

    def get_wav(self, kind: str) -> bytes:
        return self._cache.get(kind) or self._cache["done"]

    def play(self, kind: str) -> None:
        if not self.enabled or not self._is_win:
            return
        wav = self.get_wav(kind)
        try:
            import winsound
            winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception:
            pass


_TTS_STOP = object()


class SpeechSpeaker:
    """Offline Windows SAPI voice feedback worker with acoustic-echo suppression guard."""

    def __init__(
        self,
        enabled: bool = True,
        echo_tail_s: float = 0.28,
        speak_fn: Optional[Callable[[str], None]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._echo_tail_s = max(0.0, float(echo_tail_s))
        self._speak_fn = speak_fn
        self._log = logger or logging.getLogger(__name__)
        self._is_win = platform.system() == "Windows"
        self._q: queue.Queue[Any] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._speaking_now = False
        self._speaking_until = 0.0
        self._purge_requested = False
        self.interrupted_count = 0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking_now or time.monotonic() < self._speaking_until

    def interrupt(self) -> None:
        """Immediately halt queued/active speech for Skydive-style voice barge-in."""
        self._drain_queue()
        with self._lock:
            self._purge_requested = True
            self._speaking_now = False
            self._speaking_until = 0.0
            self.interrupted_count += 1

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self._drain_queue()

    def _drain_queue(self) -> None:
        while True:
            try:
                item = self._q.get_nowait()
                if item is _TTS_STOP:
                    self._q.put_nowait(_TTS_STOP)
                    break
            except queue.Empty:
                break

    def _ensure_started(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="batu-tts", daemon=True)
        self._thread.start()

    def say(self, text: str) -> None:
        clean = str(text or "").strip()
        if not self.enabled or not clean:
            return
        if self._speak_fn is not None:
            with self._lock:
                self._speaking_now = True
            try:
                self._speak_fn(clean)
            finally:
                with self._lock:
                    self._speaking_now = False
                    self._speaking_until = time.monotonic() + self._echo_tail_s
            return
            return
        if not self._is_win and self._sys_speak_cmd() is None:
            return
        self._ensure_started()
        # Keep only the latest message so spoken prompts never lag behind
        self._drain_queue()
        with self._lock:
            self._speaking_until = max(self._speaking_until, time.monotonic() + 0.6)
        try:
            self._q.put_nowait(clean)
        except queue.Full:
            pass

    def _worker(self) -> None:
        com = None
        voice = None
        if self._is_win:
            try:
                import pythoncom  # type: ignore[import-not-found]
                import win32com.client  # type: ignore[import-not-found]
                com = pythoncom
                com.CoInitialize()
                voice = win32com.client.Dispatch("SAPI.SpVoice")
                voice.Rate = 1
            except Exception as exc:
                self._log.debug("Windows SAPI voice unavailable: %s", exc)
                voice = None

        mac_say = self._sys_speak_cmd()

        try:
            while not self._stop.is_set():
                try:
                    item = self._q.get(timeout=0.4)
                except queue.Empty:
                    continue
                if item is _TTS_STOP or self._stop.is_set():
                    break
                if not self.enabled:
                    continue
                if voice is None and mac_say is None:
                    continue
                with self._lock:
                    self._speaking_now = True
                try:
                    if voice is not None:
                        with self._lock:
                            purge = self._purge_requested
                            self._purge_requested = False
                        if purge:
                            voice.Speak("", 2)
                            continue
                        voice.Speak(str(item), 0)
                    elif mac_say is not None:
                        subprocess.run([*mac_say, str(item)], check=False, shell=False, timeout=10)
                except Exception as exc:
                    self._log.debug("TTS speak error: %s", exc)
                finally:
                    with self._lock:
                        self._speaking_now = False
                        self._speaking_until = time.monotonic() + self._echo_tail_s
        finally:
            if voice is not None:
                try:
                    voice.Speak("", 2)
                except Exception:
                    pass
                voice = None
            if com is not None:
                try:
                    com.CoUninitialize()
                except Exception:
                    pass

    @staticmethod
    def _sys_speak_cmd() -> Optional[list[str]]:
        sys_nm = platform.system()
        if sys_nm == "Darwin" and shutil.which("say"):
            return ["say", "-r", "195"]
        if sys_nm == "Linux":
            for bin_name in ("spd-say", "espeak-ng", "espeak"):
                if shutil.which(bin_name):
                    return [bin_name]
        return None

    def stop(self) -> None:
        self._stop.set()
        self._drain_queue()
        try:
            self._q.put_nowait(_TTS_STOP)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

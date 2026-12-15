"""Zero-dependency procedural 50 ms WAV feedback chimes."""
from __future__ import annotations

import array
import io
import math
import platform
import wave
from typing import Mapping, Sequence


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

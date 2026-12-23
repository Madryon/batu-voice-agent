"""Skydive-adapted inline-WAV Gemini Audio STT & Hybrid offline-first wrapper (std-lib only).

Adapted from audited walidboulanouar/freefall (MIT License) audio/stt.py & providers/gemini.py:
- Converts 16 kHz mono float32 PCM chunks cleanly to WAV bytes without extra packages.
- Calls Gemini `generateContent` with `inline_data` (`audio/wav`) and `thinkingBudget: 0`
  for crystal-clear English, Hindi & Hinglish transcription when online & GEMINI_API_KEY is set.
- Falls back automatically to local CPU INT8 `WhisperInt8Engine` when offline, unconfigured,
  or rate-limited.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
import wave
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..core.redact import redact
from .engine import TranscriptResult

_DEFAULT_GEMINI_PROMPT = (
    "Transcribe this spoken PC/browser voice command verbatim in English or Romanized Hindi/Hinglish. "
    "Return ONLY the exact spoken words with no quotes, markdown, or explanation. "
    "Common commands include: hey batu, new tab, open new tab, close tab, next tab, previous tab, "
    "open youtube, open brave, open chrome, open gemini, open claude, open whatsapp web, "
    "search on youtube, backspace word, delete word, delete, type, 1828."
)


def pcm_f32_to_wav_bytes(audio_f32: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode a 16 kHz mono float32 numpy array into a standard PCM16 WAV byte payload."""
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class GeminiAudioSTT:
    """Zero-dependency Gemini Audio inline-WAV transcriber with key rotation & offline backoff."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        model: str = "gemini-2.5-flash",
        timeout_s: float = 8.0,
        backoff_s: float = 45.0,
        sample_rate: int = 16000,
        logger: Optional[logging.Logger] = None,
        http_post_fn: Optional[Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._keys = tuple(str(k).strip() for k in keys if str(k).strip())
        self._model = (model or "gemini-2.5-flash").strip()
        self._timeout_s = float(timeout_s)
        self._backoff_s = float(backoff_s)
        self._sample_rate = int(sample_rate)
        self._log = logger or logging.getLogger(__name__)
        self._http_post = http_post_fn or self._default_post
        self._time = time_fn
        self._key_idx = 0
        self._down_until = 0.0

    @property
    def available(self) -> bool:
        return bool(self._keys) and self._time() >= self._down_until

    @property
    def model_name(self) -> str:
        return self._model

    @staticmethod
    def _default_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def transcribe(
        self,
        audio_f32: np.ndarray,
        extra_hotwords: Sequence[str] = (),
    ) -> Optional[TranscriptResult]:
        """Return TranscriptResult via Gemini Audio, or None cleanly to fall back offline."""
        if not self._keys or self._time() < self._down_until:
            return None
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size < 1600:  # <100 ms
            return None

        wav_b64 = base64.b64encode(pcm_f32_to_wav_bytes(arr, self._sample_rate)).decode("ascii")
        hints = [str(w).strip() for w in extra_hotwords if str(w).strip()][:20]
        prompt = _DEFAULT_GEMINI_PROMPT
        if hints:
            prompt = f"{prompt} Priority terms: {', '.join(hints)}."

        payload: dict[str, Any] = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "audio/wav", "data": wav_b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 96,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"

        t0 = self._time()
        for _ in range(len(self._keys)):
            key = self._keys[self._key_idx % len(self._keys)]
            self._key_idx += 1
            try:
                resp = self._http_post(url, payload, {"x-goog-api-key": key}, self._timeout_s)
                cands = resp.get("candidates") or []
                if not cands:
                    return None
                parts = ((cands[0].get("content") or {}).get("parts")) or []
                text = " ".join(str(p.get("text", "")).strip() for p in parts if isinstance(p, dict)).strip()
                text = text.strip(" \t\r\n\"'")
                if not text:
                    return TranscriptResult("", filtered_reason="gemini_empty", duration_s=max(0.0, self._time() - t0))
                return TranscriptResult(
                    text=text,
                    filtered_reason="",
                    avg_logprob=-0.05,
                    no_speech_prob=0.0,
                    duration_s=max(0.0, self._time() - t0),
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    continue
                self._log.debug("GeminiAudioSTT HTTP %s: %s", exc.code, redact(str(exc), extra_secrets=self._keys))
                return None
            except OSError as exc:
                self._down_until = self._time() + self._backoff_s
                self._log.debug("GeminiAudioSTT offline/timeout (%s); falling back locally.", redact(str(exc)))
                return None
        return None


class HybridSTTEngine:
    """Offline-safe composite STT: uses Gemini Audio when enabled & online, else local Whisper INT8."""

    def __init__(
        self,
        local_engine: Any,
        cloud_stt: Optional[GeminiAudioSTT] = None,
        *,
        enabled: bool = False,
        offline_mode: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._local = local_engine
        self._cloud = cloud_stt
        self._enabled = bool(enabled)
        self._offline = bool(offline_mode)
        self._log = logger or logging.getLogger(__name__)

    @property
    def is_loaded(self) -> bool:
        return bool(self._local.is_loaded)

    @property
    def model_name(self) -> str:
        if self._enabled and not self._offline and self._cloud is not None and self._cloud.available:
            return f"{self._cloud.model_name}+{self._local.model_name}"
        return str(self._local.model_name)

    def _ensure_loaded(self) -> Any:
        return self._local._ensure_loaded()

    def unload(self) -> bool:
        return bool(self._local.unload())

    def unload_if_idle(self) -> bool:
        return bool(self._local.unload_if_idle())

    def transcribe(self, audio_f32: np.ndarray, extra_hotwords: Sequence[str] = ()) -> TranscriptResult:
        if self._enabled and not self._offline and self._cloud is not None and self._cloud.available:
            cloud_res = self._cloud.transcribe(audio_f32, extra_hotwords=extra_hotwords)
            if cloud_res is not None and (cloud_res.text or cloud_res.filtered_reason == "gemini_empty"):
                if cloud_res.text:
                    return cloud_res
        return self._local.transcribe(audio_f32, extra_hotwords=extra_hotwords)

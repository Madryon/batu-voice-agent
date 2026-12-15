"""Commit 3 tests: 90 Hz HPF, tanh RMS AGC, 400 ms pre-roll, ONNX wake word & Silero VAD."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from batu.audio import (
    AudioCaptureStream,
    HighPassFilter,
    MediaPlaybackGuard,
    SileroOnnxVAD,
    SpeechSegmenter,
    WakeWordDetector,
    rms_soft_limit_agc,
)
from batu.config import AudioConfig, WakeWordConfig


def test_highpass_attenuates_50hz_fan_hum_while_preserving_speech() -> None:
    sr = 16000
    t = np.arange(3200, dtype=np.float32) / sr
    hum_50 = (0.3 * np.sin(2.0 * np.pi * 50.0 * t)).astype(np.float32)
    voice_500 = (0.3 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)

    out_50 = HighPassFilter(90.0, sr).process(hum_50)
    out_500 = HighPassFilter(90.0, sr).process(voice_500)

    rms_in_50 = float(np.sqrt(np.mean(np.square(hum_50[400:]))))
    rms_out_50 = float(np.sqrt(np.mean(np.square(out_50[400:]))))
    rms_in_500 = float(np.sqrt(np.mean(np.square(voice_500[400:]))))
    rms_out_500 = float(np.sqrt(np.mean(np.square(out_500[400:]))))

    assert rms_out_50 < rms_in_50 * 0.55
    assert rms_out_500 > rms_in_500 * 0.80


def test_agc_amplifies_whisper_and_soft_limits_peaks() -> None:
    whisper = np.full(512, 0.005, dtype=np.float32)
    boosted = rms_soft_limit_agc(whisper, target_rms=0.12, max_gain=28.0)
    assert float(np.sqrt(np.mean(np.square(boosted)))) > 0.08
    assert float(np.max(np.abs(boosted))) <= 1.0

    loud = np.full(512, 0.9, dtype=np.float32)
    limited = rms_soft_limit_agc(loud, target_rms=0.12, max_gain=28.0)
    assert float(np.max(np.abs(limited))) < 1.0


def test_whisper_mode_capture_and_400ms_preroll_segmentation() -> None:
    stream = AudioCaptureStream(AudioConfig())
    assert stream.current_max_gain() == 14.0
    stream.set_whisper_mode(True)
    assert stream.current_max_gain() == 28.0

    class _FakeIn:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeOrtSession:
        def get_inputs(self) -> list[_FakeIn]:
            return [_FakeIn("input"), _FakeIn("state"), _FakeIn("sr")]

        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            peak = float(np.max(np.abs(feed["input"][:, 64:])))
            prob = 0.25 if peak > 0.04 else 0.05
            return [np.array([[prob]], dtype=np.float32), feed["state"]]

    vad = SileroOnnxVAD(
        Path("unused.onnx"),
        threshold=0.30,
        whisper_threshold=0.22,
        session_factory=lambda _p: _FakeOrtSession(),
    )
    assert vad.active_threshold == 0.30
    vad.set_whisper_mode(True)
    assert vad.active_threshold == 0.22  # 0.25 whisper peak now triggers speech cleanly

    seg = SpeechSegmenter(vad, sample_rate=16000, chunk_samples=512, preroll_ms=400, silence_ms=128, min_speech_ms=64)
    # 13 frames (~416 ms) tagged silent before speech arrives
    for idx in range(13):
        chunk = np.full(512, 0.001 + idx * 0.0001, dtype=np.float32)
        assert seg.accept_chunk(chunk) is None

    # 3 voiced whisper frames followed by 4 silent tail frames
    for _ in range(3):
        assert seg.accept_chunk(np.full(512, 0.06, dtype=np.float32)) is None
    utt = None
    for _ in range(4):
        utt = seg.accept_chunk(np.zeros(512, dtype=np.float32))
    assert utt is not None
    # Total includes 13 preroll frames (~416 ms) + 3 speech + 4 tail = 20 * 512 samples
    assert utt.size >= 13 * 512


def test_wake_word_onnx_and_media_guard(tmp_path: Path) -> None:
    ww_dir = tmp_path / "wakeword"
    ww_dir.mkdir()
    (ww_dir / "hey_jarvis_v0.1.onnx").write_bytes(b"fake")

    class _FakeOWW:
        def predict(self, _pcm16: np.ndarray) -> dict[str, float]:
            return {"hey_jarvis": 0.92}

    guard = MediaPlaybackGuard(use_pycaw=False, pause_during_media=True)
    guard.set_manual_pause(True)
    detector = WakeWordDetector(
        WakeWordConfig(threshold=0.5, frame_samples=1280, cooldown_s=0.0),
        tmp_path,
        media_guard=guard,
        model_factory=lambda _p: _FakeOWW(),
    )
    assert detector.available is True
    chunk = np.full(1280, 0.2, dtype=np.float32)
    assert detector.accept_chunk(chunk) is False  # Blocked while media pause active
    guard.set_manual_pause(False)
    assert detector.accept_chunk(chunk) is True

    # Configuring hey_batu must never load an unrelated hey_jarvis ONNX model when unmocked
    batu_det = WakeWordDetector(
        WakeWordConfig(phrase="hey_batu", model_name="hey_batu.onnx"),
        tmp_path,
        media_guard=guard,
    )
    assert batu_det.available is False


def test_silero_v6_dynamic_shape_with_576_context() -> None:
    class _FakeInV6:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    captured: dict[str, tuple[int, ...]] = {}

    class _FakeOrtV6:
        def get_inputs(self) -> list[_FakeInV6]:
            return [
                _FakeInV6("input", ["seq_len", 576]),
                _FakeInV6("h", [1, 1, 128]),
                _FakeInV6("c", [1, 1, 128]),
            ]

        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            captured["input"] = feed["input"].shape
            captured["h"] = feed["h"].shape
            captured["c"] = feed["c"].shape
            assert "sr" not in feed
            return [np.array([[0.35]], dtype=np.float32), feed["h"], feed["c"]]

    vad = SileroOnnxVAD(Path("v6.onnx"), threshold=0.30, session_factory=lambda _p: _FakeOrtV6())
    voiced, prob = vad.is_speech(np.full(512, 0.05, dtype=np.float32))
    assert voiced is True and prob > 0.30
    assert captured == {"input": (1, 576), "h": (1, 1, 128), "c": (1, 1, 128)}


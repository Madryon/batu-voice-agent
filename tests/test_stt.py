"""Commit 4 tests: Lazy Whisper INT8 engine, auto-unload, hallucination filter & SymSpell learning."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from batu.config import HardwareConfig, STTConfig
from batu.core import MemoryStore
from batu.stt import AutocorrectPipeline, WhisperInt8Engine, is_hallucination


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeSeg:
    def __init__(self, text: str, no_speech_prob: float = 0.05, avg_logprob: float = -0.2) -> None:
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob


def test_whisper_lazy_load_thermal_caps_and_auto_unload(tmp_path: Path) -> None:
    clk = _Clock(1000.0)
    captured_kwargs: dict[str, object] = {}

    class _FakeWhisperModel:
        def __init__(self, model_dir: str, **kwargs: object) -> None:
            captured_kwargs["model_dir"] = model_dir
            captured_kwargs.update(kwargs)

        def transcribe(self, _audio: np.ndarray, **kwargs: object) -> tuple[list[_FakeSeg], object]:
            captured_kwargs["transcribe_kwargs"] = kwargs
            return [_FakeSeg("open chrome")], object()

    engine = WhisperInt8Engine(
        models_dir=tmp_path,
        model_name="base.en",
        stt_cfg=STTConfig(),
        hw_cfg=HardwareConfig(cpu_threads=2, num_workers=1),
        auto_unload_s=150,
        model_factory=lambda d, **kw: _FakeWhisperModel(d, **kw),
        time_fn=clk,
    )
    assert engine.is_loaded is False  # Zero weight load at startup

    res = engine.transcribe(np.ones(1600, dtype=np.float32), extra_hotwords=("open chrome",))
    assert res.text == "open chrome"
    assert engine.is_loaded is True
    assert captured_kwargs["device"] == "cpu"
    assert captured_kwargs["compute_type"] == "int8"
    assert captured_kwargs["cpu_threads"] == 2
    assert captured_kwargs["num_workers"] == 1
    assert captured_kwargs["local_files_only"] is True
    assert captured_kwargs["transcribe_kwargs"]["beam_size"] == 1  # type: ignore[index]

    clk.now += 100.0
    assert engine.unload_if_idle() is False
    clk.now += 60.0
    assert engine.unload_if_idle() is True
    assert engine.is_loaded is False


def test_hallucination_filters_silence_and_phantoms() -> None:
    assert is_hallucination("thank you for watching", [_FakeSeg("thank you for watching")])
    assert is_hallucination("subscribe", [_FakeSeg("subscribe")])
    assert is_hallucination("and see you in the next video!", [_FakeSeg("and see you in the next video!")])
    assert is_hallucination("open vscode, open vscode, open vscode", [_FakeSeg("open vscode, open vscode, open vscode")]) == "repeat_loop"
    assert is_hallucination("   ", [_FakeSeg("   ")]) == "empty"
    assert is_hallucination("hello world", [_FakeSeg("hello world", no_speech_prob=0.85)]).startswith("no_speech_prob")
    assert is_hallucination("open downloads", [_FakeSeg("open downloads", no_speech_prob=0.10)]) == ""


def test_autocorrect_sqlite_learning_symspell_and_whitelist() -> None:
    mem = MemoryStore(":memory:")
    pipe = AutocorrectPipeline(memory=mem, whitelist=("OpenJarvis",))
    try:
        assert pipe.is_loaded is False
        pipe.teach("crome", "Chrome")
        corrected = pipe.correct("opne crome and run pytest for OpenJarvis")
        assert "open" in corrected.lower()
        assert "Chrome" in corrected
        assert "pytest" in corrected
        assert "OpenJarvis" in corrected
        pipe.unload()
        assert pipe.is_loaded is False
    finally:
        mem.close()

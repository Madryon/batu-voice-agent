"""Tests for backspace word, forward Delete key, fumble recovery & personal voice training."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from batu.audio import AudioCaptureStream
from batu.config import AudioConfig, BatuConfig, HardwareConfig, STTConfig
from batu.core import AgentState, MemoryStore
from batu.main import BatuDaemon
from batu.router import CommandRouter
from batu.stt import (
    VoiceAdaptationTrainer,
    WhisperInt8Engine,
    apply_voice_phonetics,
    clean_fumbles,
    measure_noise_floor_rms,
    parse_spoken_repair,
)
from batu.tools import AppsWebToolkit, ClipboardTyper, register_all_tools


def test_backspace_word_delete_key_and_multi_count_hotkeys() -> None:
    hotkeys: list[tuple[str, ...]] = []
    typer = ClipboardTyper(
        clipboard_get=lambda: "orig",
        clipboard_set=lambda _v: None,
        send_hotkey_fn=lambda *ks: hotkeys.append(ks),
        restore_delay_s=0.0,
        system_name="Windows",
    )
    router = CommandRouter()

    # Backspace word deletes a whole word (Ctrl+Backspace), NOT single letter
    r_bw = router.route("backspace word")
    assert r_bw.steps[0].tool == "dictation_edit"
    res = typer.edit(r_bw.steps[0].args["action"], count=r_bw.steps[0].args.get("count", 1))
    assert res.ok is True and hotkeys[-1] == ("ctrl", "backspace")

    # Multi-word backspace ("backspace 3 words" & "backspace two words")
    hotkeys.clear()
    r_b3w = router.route("backspace 3 words")
    assert r_b3w.steps[0].args == {"action": "delete_word", "count": 3}
    typer.edit(r_b3w.steps[0].args["action"], count=r_b3w.steps[0].args["count"])
    assert hotkeys == [("ctrl", "backspace")] * 3

    r_b2w = router.route("delete two words")
    assert r_b2w.steps[0].args == {"action": "delete_word", "count": 2}

    # Backspace 3 letters
    hotkeys.clear()
    r_b3 = router.route("backspace 3")
    assert r_b3.steps[0].args == {"action": "backspace", "count": 3}
    typer.edit("backspace", count=r_b3.steps[0].args["count"])
    assert hotkeys == [("backspace",)] * 3

    # Forward Delete button ("delete", "press delete", "delete 2")
    hotkeys.clear()
    for phrase in ("delete", "press delete", "delete button", "delete key"):
        r_del = router.route(phrase)
        assert r_del.steps[0].tool == "dictation_edit" and r_del.steps[0].args["action"] == "delete"
    typer.edit("delete", count=1)
    assert hotkeys[-1] == ("delete",)

    hotkeys.clear()
    r_d2 = router.route("delete 2")
    typer.edit(r_d2.steps[0].args["action"], count=r_d2.steps[0].args["count"])
    assert hotkeys == [("delete",)] * 2

    # Delete all & delete line & enter
    hotkeys.clear()
    assert router.route("delete all").steps[0].args["action"] == "delete_all"
    typer.edit("delete_all")
    assert hotkeys == [("ctrl", "a"), ("backspace",)]

    hotkeys.clear()
    typer.edit("delete_line")
    assert hotkeys == [("home",), ("shift", "end"), ("backspace",)]
    assert router.route("enter").steps[0].args["action"] == "new_line"

    # macOS uses Alt+Backspace for word delete
    mac_keys: list[tuple[str, ...]] = []
    mac_typer = ClipboardTyper(
        clipboard_get=lambda: "",
        clipboard_set=lambda _v: None,
        send_hotkey_fn=lambda *ks: mac_keys.append(ks),
        restore_delay_s=0.0,
        system_name="Darwin",
    )
    mac_typer.edit("delete_word")
    assert mac_keys[-1] == ("alt", "backspace")


def test_fumble_and_real_log_phonetic_recovery() -> None:
    router = CommandRouter()

    # Self-correction & stutter cleaning
    assert clean_fumbles("uh, like, open open youtube") == "open youtube"
    assert clean_fumbles("open chrome wait no open brave") == "open brave"

    # Real mishears from Batu Mic Log repaired cleanly
    assert apply_voice_phonetics("back v, back space 3 world") == "backspace 3 word"
    assert router.route("back v, back space 3 world").steps[0].args == {"action": "delete_word", "count": 3}

    assert router.route("batu face").steps[0].args["action"] == "backspace"
    assert router.route("next vscode").steps[0].args["action"] == "backspace"
    assert router.route("close 10").steps[0].args["action"] == "close_tab"
    assert router.route("deludor").steps[0].args["action"] == "delete"
    assert router.route("remove all the text").steps[0].args["action"] == "delete_all"

    assert parse_spoken_repair("no, i said open youtube") == "open youtube"
    assert parse_spoken_repair("nahi maine backspace word bola") == "backspace word"


def test_voice_trainer_noise_calibration_hotwords_and_spoken_repair(tmp_path: Path) -> None:
    mem = MemoryStore(":memory:")
    trainer = VoiceAdaptationTrainer(memory=mem)

    t = np.arange(1600, dtype=np.float32) / 16000.0
    ambient = (0.0014 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    floor = measure_noise_floor_rms(ambient)
    assert 0.001 < floor < 0.0025
    trainer.save_noise_floor(floor)
    assert abs(trainer.load_noise_floor() - floor) < 1e-6

    stream = AudioCaptureStream(AudioConfig())
    stream.set_noise_floor(floor)
    # Ambient noise slightly with DC offset should not amplify when below calibrated floor
    dc_ambient = np.full(512, 0.0501, dtype=np.float32)
    processed = stream.preprocess_chunk(dc_ambient)
    assert float(np.max(np.abs(processed))) < 0.01

    res = trainer.adapt_phrase("open youtube", "open you do")
    assert res.learned is True
    assert mem.apply_corrections("open you do") == "open youtube"

    # Hotwords are passed cleanly into Whisper transcribe
    captured: dict[str, object] = {}

    class _FakeModel:
        def transcribe(self, _audio: np.ndarray, **kwargs: object) -> tuple[list[object], object]:
            captured.update(kwargs)
            return [SimpleNamespace(text="backspace word", no_speech_prob=0.05, avg_logprob=-0.1)], object()

    engine = WhisperInt8Engine(
        tmp_path, "base.en", STTConfig(), HardwareConfig(),
        model_factory=lambda *_a, **_kw: _FakeModel(),
    )
    out = engine.transcribe(np.ones(1600, dtype=np.float32), extra_hotwords=("backspace word", "delete"))
    assert out.text == "backspace word"
    assert "backspace word" in str(captured.get("hotwords", ""))

    # Daemon spoken repair ("no, i said open youtube") learns SQLite rule & executes immediately
    urls: list[str] = []
    hotkeys: list[tuple[str, ...]] = []
    cfg = BatuConfig()
    typer = ClipboardTyper(
        clipboard_get=lambda: "", clipboard_set=lambda _v: None,
        send_hotkey_fn=lambda *ks: hotkeys.append(ks), restore_delay_s=0.0, system_name="Windows",
    )
    apps = AppsWebToolkit(cfg.app_aliases, open_url_fn=lambda u: (urls.append(u), True)[1], system_name="Windows")
    daemon = BatuDaemon(cfg, headless=True, memory=mem, stt=engine, typer=typer)
    daemon.registry = type(daemon.registry)(memory=mem, bus=daemon.bus)
    register_all_tools(daemon.registry, cfg, memory=mem, autocorrect=daemon.autocorrect, typer=typer, apps_web=apps)
    try:
        daemon.state_machine.wake()
        # Inline dictation edit inside DICTATION mode supports "backspace word" & "delete"
        daemon.handle_transcript("start typing")
        assert daemon.state_machine.state == AgentState.DICTATION
        assert "delete word" in daemon.handle_transcript("backspace word")
        assert hotkeys[-1] == ("ctrl", "backspace")
        assert "delete" in daemon.handle_transcript("delete")
        assert hotkeys[-1] == ("delete",)
        daemon.handle_transcript("stop typing")

        # Spoken mishear repair learns & executes target
        daemon.handle_transcript("unrecognized phrase")
        msg = daemon.handle_transcript("no, i said open github")
        assert "Learned" in msg
        assert urls[-1] == "https://github.com"
        assert "Opened github" in daemon.handle_transcript("unrecognized phrase")
    finally:
        daemon.shutdown()


def test_train_voice_script_mock_passes() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "train_voice.py"), "--mock"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Adapted=True" in proc.stdout

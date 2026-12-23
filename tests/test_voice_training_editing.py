"""Tests for backspace word, forward Delete key, fumble recovery & personal voice training."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from batu.audio import AudioCaptureStream
from batu.config import APIConfig, AudioConfig, BatuConfig, HardwareConfig, STTConfig
from batu.core import AgentState, MemoryStore, RiskTier, ToolRegistry, ToolResult, redact
from batu.main import BatuDaemon
from batu.router import CommandRouter, HybridBrain
from batu.stt import (
    GeminiAudioSTT,
    HybridSTTEngine,
    VoiceAdaptationTrainer,
    WhisperInt8Engine,
    apply_voice_phonetics,
    clean_fumbles,
    measure_noise_floor_rms,
    parse_spoken_repair,
    pcm_f32_to_wav_bytes,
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


def test_new_tab_real_log_repairs_and_comma_and_type_chaining() -> None:
    router = CommandRouter()

    for phrase in ("new tab", "open new tab", "new dev", "new stamp", "new dab", "new tab kholo"):
        res = router.route(phrase)
        assert res.kind == "steps", phrase
        assert res.steps[0].tool == "hotkey_action" and res.steps[0].args["action"] == "new_tab", phrase

    for phrase in ("close tab", "close dab", "close gem", "close dev", "close 10", "tab band karo"):
        res = router.route(phrase)
        assert res.kind == "steps", phrase
        assert res.steps[0].tool == "hotkey_action" and res.steps[0].args["action"] == "close_tab", phrase

    assert router.route("close breathe").steps[0].args["name"] == "brave"

    r_type_comma = router.route("type, my name is Ankit")
    assert r_type_comma.steps[0].tool == "type_text"
    assert r_type_comma.steps[0].args["text"] == "my name is Ankit"

    r_yt_only = router.route("search in youtube")
    assert r_yt_only.steps[0].tool == "open_app" and r_yt_only.steps[0].args["name"] == "youtube"

    r_yt_q = router.route("search lo fi beats in youtube")
    assert r_yt_q.steps[0].tool == "web_search"
    assert r_yt_q.steps[0].args["engine"] == "youtube"
    assert r_yt_q.steps[0].args["query"] == "lo fi beats"

    r_chain = router.route("open youtube and type python tutorial")
    assert len(r_chain.steps) == 2
    assert r_chain.steps[0].tool == "open_app" and r_chain.steps[0].args["name"] == "youtube"
    assert r_chain.steps[1].tool == "type_text" and r_chain.steps[1].args["text"] == "python tutorial"

    mem = MemoryStore(":memory:")
    added = VoiceAdaptationTrainer(memory=mem).seed_common_repairs()
    assert added >= 5
    assert mem.apply_corrections("new stamp") == "new tab"


def test_gemini_audio_stt_and_xai_grok_routing_with_offline_fallback(tmp_path: Path) -> None:
    wav_bytes = pcm_f32_to_wav_bytes(np.zeros(3200, dtype=np.float32), 16000)
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"

    seen: list[tuple[str, dict[str, object], dict[str, str]]] = []
    calls = 0

    def _post_ok(url: str, payload: dict[str, object], headers: dict[str, str], _timeout: float) -> dict[str, object]:
        nonlocal calls
        calls += 1
        seen.append((url, payload, headers))
        if calls == 1:
            import urllib.error
            raise urllib.error.HTTPError(url, 429, "rate limit", {}, None)  # type: ignore[arg-type]
        return {"candidates": [{"content": {"parts": [{"text": "open new tab"}]}}]}

    gem = GeminiAudioSTT(("key-one", "key-two"), model="gemini-2.5-flash", http_post_fn=_post_ok)
    local = WhisperInt8Engine(
        tmp_path, "base.en", STTConfig(), HardwareConfig(),
        model_factory=lambda *_a, **_kw: SimpleNamespace(
            transcribe=lambda *_args, **_kw2: ([SimpleNamespace(text="new tab", no_speech_prob=0.05, avg_logprob=-0.1)], object())
        ),
    )
    hybrid = HybridSTTEngine(local, gem, enabled=True, offline_mode=False)

    out = hybrid.transcribe(np.ones(3200, dtype=np.float32), extra_hotwords=("new tab",))
    assert out.text == "open new tab"
    assert len(seen) == 2 and seen[1][2].get("x-goog-api-key") == "key-two"

    # Network failure gracefully falls back to local INT8 Whisper without raising
    gem_offline = GeminiAudioSTT(("key-one",), http_post_fn=lambda *_a: (_ for _ in ()).throw(OSError("offline")))
    hybrid_offline = HybridSTTEngine(local, gem_offline, enabled=True, offline_mode=False)
    fallback_out = hybrid_offline.transcribe(np.ones(3200, dtype=np.float32))
    assert fallback_out.text == "new tab"

    # xAI Grok API routing & secret redaction check
    grok_calls: list[tuple[str, dict[str, object], dict[str, str]]] = []

    def _grok_post(url: str, payload: dict[str, object], headers: dict[str, str], _timeout: float) -> dict[str, object]:
        grok_calls.append((url, payload, headers))
        return {"choices": [{"message": {"content": '{"steps":[{"tool":"hotkey_action","args":{"action":"new_tab"}}],"say":"Opening new tab"}'}}]}

    reg = ToolRegistry(memory=MemoryStore(":memory:"))
    reg.register("hotkey_action", "hotkey", RiskTier.SAFE, lambda a: ToolResult(True, "ok"), arg_keys=("action",))
    brain = HybridBrain(
        APIConfig(local_llm_url="", xai_keys=("xai-secret-token-123456",), xai_model="grok-4.3"),
        CommandRouter(),
        http_post_fn=_grok_post,
    )
    dec = brain.resolve("please add another browser page", reg)
    assert dec.kind == "plan" and dec.provider == "xai"
    assert dec.steps[0].args["action"] == "new_tab"
    assert grok_calls[0][0] == "https://api.x.ai/v1/chat/completions"
    assert redact("XAI_API_KEY=my-secret-grok-key-99999") == "XAI_API_KEY=[redacted]"

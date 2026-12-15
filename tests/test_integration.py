"""Commit 7 end-to-end integration tests: pipeline cycle, learning loop, confirm expiry & benchmark."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from batu.audio import SileroOnnxVAD, SpeechSegmenter, WakeWordDetector
from batu.config import BatuConfig, HardwareConfig, RuntimeProfile, STTConfig, WakeWordConfig
from batu.core import AgentState, MemoryStore, StateMachine
from batu.main import BatuDaemon
from batu.stt import WhisperInt8Engine
from batu.tools import AppsWebToolkit, ClipboardTyper, FilesystemNavigator, SystemCLIToolkit, register_all_tools
from scripts.benchmark import run_benchmark


class _Clock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_full_end_to_end_pipeline_wake_learn_dictate_confirm_sleep(tmp_path: Path) -> None:
    clk = _Clock(500.0)
    mem = MemoryStore(":memory:")
    cfg = BatuConfig()
    ww_dir = tmp_path / "wakeword"
    ww_dir.mkdir()
    (ww_dir / "hey_jarvis_v0.1.onnx").write_bytes(b"fake")

    class _FakeOWW:
        def predict(self, _pcm16: np.ndarray) -> dict[str, float]:
            return {"hey_jarvis": 0.91}

    wake = WakeWordDetector(
        WakeWordConfig(threshold=0.5, frame_samples=1280, cooldown_s=0.0),
        tmp_path,
        model_factory=lambda _p: _FakeOWW(),
        time_fn=clk,
    )

    class _FakeSeg:
        def __init__(self, txt: str) -> None:
            self.text = txt
            self.no_speech_prob = 0.05
            self.avg_logprob = -0.2

    stt = WhisperInt8Engine(
        tmp_path, "tiny.en", STTConfig(), HardwareConfig(),
        auto_unload_s=90,
        model_factory=lambda *a, **kw: SimpleNamespace(transcribe=lambda *x, **y: ([_FakeSeg("git status")], None)),
        time_fn=clk,
    )

    pasted: list[str] = []
    ran: list[list[str]] = []
    typer = ClipboardTyper(
        clipboard_get=lambda: "orig",
        clipboard_set=lambda _v: None,
        send_hotkey_fn=lambda *_k: None,
        restore_delay_s=0.0,
    )
    orig_paste = typer.paste_text
    typer.paste_text = lambda s: (pasted.append(s), orig_paste(s))[1]  # type: ignore[method-assign]

    nav = FilesystemNavigator(memory=mem, initial_dir=tmp_path)
    apps = AppsWebToolkit(cfg.app_aliases, open_url_fn=lambda _u: True,
                          run_fn=lambda argv, **kw: (ran.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1])
    cli = SystemCLIToolkit(nav, run_fn=lambda argv, **kw: (ran.append(list(argv)), SimpleNamespace(returncode=0, stdout="## main", stderr=""))[1])

    daemon = BatuDaemon(
        cfg,
        runtime=RuntimeProfile(eco_mode=True, free_ram_gb=1.6, stt_model_name="tiny.en", stt_auto_unload_s=90),
        headless=True,
        memory=mem,
        stt=stt,
        wake_detector=wake,
        typer=typer,
    )
    daemon.state_machine = StateMachine(command_idle_timeout_s=15.0, confirm_timeout_s=5.0,
                                        initial_state=AgentState.SLEEP, time_fn=clk,
                                        on_change=daemon._on_state_change)
    daemon.registry = type(daemon.registry)(memory=mem, bus=daemon.bus)
    register_all_tools(daemon.registry, cfg, memory=mem, autocorrect=daemon.autocorrect,
                       typer=typer, apps_web=apps, navigator=nav, system_cli=cli)
    daemon.bus.start()
    try:
        # 1. Start asleep: random speech ignored, wake frame transitions SLEEP -> COMMAND
        assert daemon.state_machine.state == AgentState.SLEEP
        assert daemon.handle_transcript("open chrome") == ""
        assert wake.accept_chunk(np.full(1280, 0.15, dtype=np.float32)) is True
        daemon.state_machine.wake()
        assert daemon.state_machine.state == AgentState.COMMAND

        # 2. Transcribe via lazy STT + run chained dev CLI command
        stt_res = daemon.stt.transcribe(np.ones(1600, dtype=np.float32))
        assert stt_res.text == "git status" and daemon.stt.is_loaded is True
        assert "main" in daemon.handle_transcript(stt_res.text)

        # 3. Learning loop persists in SQLite & applies inside DICTATION
        assert "Learned replacement" in daemon.handle_transcript("replace crome with Chrome")
        daemon.handle_transcript("start typing")
        assert daemon.state_machine.state == AgentState.DICTATION
        daemon.handle_transcript("open crome")
        assert pasted[-1] == "open Chrome "
        daemon.handle_transcript("stop typing")

        # 4. Tier-3 expiry vs confirm
        daemon.handle_transcript("shut down pc")
        assert daemon.state_machine.state == AgentState.AWAITING_CONFIRM
        clk.now += 6.0  # Confirmation window expires after 5s
        assert daemon.state_machine.state == AgentState.COMMAND
        assert ["shutdown", "/s", "/t", "5"] not in ran

        # 5. Idle unload releases STT weights cleanly when moving past 90s eco threshold
        clk.now += 95.0
        assert daemon.stt.unload_if_idle() is True and daemon.stt.is_loaded is False
        assert daemon.state_machine.state == AgentState.SLEEP
    finally:
        daemon.shutdown()


def test_benchmark_profiler_mock_within_budget() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "benchmark.py"), "--mock", "--cycles", "3", "--assert-budget"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "Idle=" in proc.stdout and "Steady RTF=" in proc.stdout

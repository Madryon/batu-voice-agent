"""Commit 6 tests: hardware eco-mode, priority capping, chimes, orb colors, and main orchestration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from batu.config import BatuConfig, HardwareConfig, RuntimeProfile, STTConfig
from batu.core import AgentState, MemoryStore
from batu.main import BatuDaemon, apply_thermal_process_priority, main as cli_main
from batu.stt import WhisperInt8Engine
from batu.tools import AppsWebToolkit, ClipboardTyper, FilesystemNavigator, SystemCLIToolkit
from batu.ui import ORB_COLORS, ChimePlayer, StatusOrb


def test_hardware_priority_and_dry_check(tmp_path: Path) -> None:
    niced: list[int] = []
    fake_proc = SimpleNamespace(nice=lambda v: niced.append(v))
    ok = apply_thermal_process_priority(True, process_obj=fake_proc, system_name="Linux")
    assert ok is True and niced == [10]
    assert cli_main(["--dry-check"]) == 0


def test_chimes_and_static_orb_state_colors() -> None:
    chimes = ChimePlayer(enabled=False)
    for kind in ("wake", "confirm", "done", "dictation_on", "dictation_off", "sleep", "error"):
        wav = chimes.get_wav(kind)
        assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE" and len(wav) > 500
    assert ORB_COLORS[AgentState.SLEEP] == "#8e9297"
    assert ORB_COLORS[AgentState.COMMAND] == "#22c55e"
    assert ORB_COLORS[AgentState.DICTATION] == "#3b82f6"
    assert ORB_COLORS[AgentState.AWAITING_CONFIRM] == "#f59e0b"
    assert ORB_COLORS[AgentState.MUTED] == "#ef4444"

    orb = StatusOrb(enabled=False)
    orb.set_state(AgentState.DICTATION)
    orb.set_feedback(heard="test", output="ok")
    assert orb.current_color == ORB_COLORS[AgentState.DICTATION]


def test_daemon_end_to_end_text_dictation_confirm_and_unload(tmp_path: Path) -> None:
    pasted: list[str] = []
    ran: list[list[str]] = []
    cfg = BatuConfig()
    mem = MemoryStore(":memory:")
    fake_stt = WhisperInt8Engine(
        tmp_path, "tiny.en", STTConfig(), HardwareConfig(),
        auto_unload_s=90, model_factory=lambda *a, **kw: SimpleNamespace(transcribe=lambda *x, **y: ([], None)),
    )
    nav = FilesystemNavigator(memory=mem, initial_dir=tmp_path)
    apps = AppsWebToolkit(cfg.app_aliases, open_url_fn=lambda _u: True,
                          run_fn=lambda argv, **kw: (ran.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
                          system_name="Windows")
    cli = SystemCLIToolkit(nav, run_fn=lambda argv, **kw: (ran.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
                           system_name="Windows")
    typer = ClipboardTyper(clipboard_get=lambda: "old", clipboard_set=lambda _s: None,
                           send_hotkey_fn=lambda *_k: None, restore_delay_s=0.0,
                           system_name="Windows")
    typer_records: list[str] = []
    orig_paste = typer.paste_text
    typer.paste_text = lambda s: (typer_records.append(s), orig_paste(s))[1]  # type: ignore[method-assign]

    daemon = BatuDaemon(
        cfg,
        runtime=RuntimeProfile(eco_mode=True, free_ram_gb=1.5, stt_model_name="tiny.en", stt_auto_unload_s=90),
        headless=True,
        memory=mem,
        stt=fake_stt,
        typer=typer,
    )
    daemon.tools.apps_web = apps
    daemon.tools.system_cli = cli
    # Re-register patched toolkits cleanly
    daemon.registry = type(daemon.registry)(memory=mem, bus=daemon.bus)
    from batu.tools import register_all_tools
    register_all_tools(daemon.registry, cfg, memory=mem, autocorrect=daemon.autocorrect,
                       typer=typer, apps_web=apps, navigator=nav, system_cli=cli)
    try:
        daemon.state_machine.wake()
        assert daemon.handle_transcript("whisper mode") == "Whisper Mode ON."
        assert daemon.audio.whisper_mode is True and daemon.vad.active_threshold == 0.22

        assert daemon.handle_transcript("start typing") == "Dictation mode active."
        daemon.handle_transcript("hello world")
        assert len(typer_records) == 1 and "hello world" in typer_records[0]

        assert daemon.handle_transcript("stop typing") == "Command mode active."
        assert daemon.handle_transcript("type on screen") == "Dictation mode active."
        daemon.handle_transcript("spoken on screen")
        assert "spoken on screen" in typer_records[-1]
        assert daemon.handle_transcript("stop typing on screen") == "Command mode active."
        daemon.handle_transcript("type this instant note")
        assert typer_records[-1] == "instant note"
        gate_msg = daemon.handle_transcript("turn off the pc")
        assert "confirm" in gate_msg.lower() and "passcode" in gate_msg.lower()
        assert daemon.state_machine.state == AgentState.AWAITING_CONFIRM

        # Saying "confirm"/"yes" alone asks for passcode instead of shutting down
        ask_code = daemon.handle_transcript("yes")
        assert "passcode" in ask_code.lower()
        assert daemon.state_machine.state == AgentState.AWAITING_CONFIRM
        assert not any(argv[:2] == ["shutdown", "/s"] for argv in ran)

        # Wrong passcode cancels cleanly
        wrong_msg = daemon.handle_transcript("1234")
        assert "incorrect passcode" in wrong_msg.lower()
        assert daemon.state_machine.state == AgentState.COMMAND
        assert not any(argv[:2] == ["shutdown", "/s"] for argv in ran)

        # Correct spoken/numeric passcode (1828) executes shutdown
        daemon.handle_transcript("shut down pc")
        assert daemon.state_machine.state == AgentState.AWAITING_CONFIRM
        daemon.handle_transcript("eighteen twenty eight")
        assert ran[-1] == ["shutdown", "/s", "/t", "5"]

        # Wake word Hey Batu (not Hey Jarvis), spoken listening prompt & close-last tracking
        daemon.state_machine.sleep()
        assert daemon.handle_transcript("hey jarvis") == ""
        assert daemon.state_machine.state == AgentState.SLEEP
        spoken_msgs: list[str] = []
        from batu.ui import SpeechSpeaker
        daemon.speaker = SpeechSpeaker(enabled=True, echo_tail_s=0.0, speak_fn=spoken_msgs.append)
        wake_out = daemon.handle_transcript("hey batu")
        assert "listening" in wake_out.lower()
        assert daemon.state_machine.state == AgentState.COMMAND
        assert "I am listening" in spoken_msgs
        assert daemon.handle_transcript("are you listening") == "Yes, I am listening."

        assert "Commands:" in daemon.handle_transcript("help")
        assert "COMMAND mode" in daemon.handle_transcript("hello batu")
        assert daemon.handle_transcript("exit batu") == "Closing Batu."
        assert daemon.stop_event.is_set() is True
    finally:
        daemon.shutdown()


def test_ui_skydive_overlay_live_partial_redaction_and_tts_interrupt() -> None:
    from batu.tools.screen_inspect import UIElement
    from batu.ui import SpeechSpeaker

    orb = StatusOrb(enabled=False)
    orb.show_live_partial("open youtube with key sk-proj-secret12345678")
    assert "sk-proj-secret12345678" not in orb.last_heard
    assert "[redacted]" in orb.last_heard

    orb.show_overlay("numbers", [UIElement(1, "Button", "Search", 10, 20, 40, 20)])
    assert "#1:Search" in orb.last_output
    orb.show_overlay("highlight", UIElement(2, "Button", "Go", 100, 100, 20, 20))
    assert "#2 Go (110,110)" in orb.last_output
    orb.show_overlay("clear")
    assert "cleared" in orb.last_output.lower()

    spk = SpeechSpeaker(enabled=True)
    spk.interrupt()
    assert spk.is_speaking is False and spk.interrupted_count == 1


def test_daemon_skydive_killswitch_routines_and_dynamic_confirm(tmp_path: Path) -> None:
    from batu.audio import ESC_KEYCODE
    from batu.tools import register_all_tools
    from batu.tools.screen_inspect import ScreenInspector, ScreenSnapshot, UIElement

    cfg = BatuConfig()
    mem = MemoryStore(":memory:")
    clicks: list[tuple[str, int, int]] = []
    fake_snap = ScreenSnapshot(
        window_title="Store",
        process_name="brave.exe",
        elements=(
            UIElement(1, "Button", "Search", 50, 50, 80, 30),
            UIElement(2, "Button", "Buy Now", 200, 200, 100, 40),
        ),
    )
    ins = ScreenInspector(
        inspect_fn=lambda: fake_snap,
        pointer_fn=lambda k, x, y: (clicks.append((k, x, y)), True)[1],
    )
    fake_stt = WhisperInt8Engine(
        tmp_path, "tiny.en", STTConfig(), HardwareConfig(),
        auto_unload_s=90, model_factory=lambda *a, **kw: SimpleNamespace(transcribe=lambda *x, **y: ([], None)),
    )
    daemon = BatuDaemon(cfg, headless=True, memory=mem, stt=fake_stt)
    daemon.registry = type(daemon.registry)(memory=mem, bus=daemon.bus)
    daemon.tools = register_all_tools(
        daemon.registry, cfg, memory=mem, autocorrect=daemon.autocorrect,
        typer=daemon.typer, inspector=ins, on_overlay=daemon._handle_overlay,
        dry_run_getter=lambda: daemon.dry_run,
    )
    try:
        daemon.state_machine.wake()
        # Noise-only tags ignored cleanly
        assert daemon.handle_transcript("[BLANK_AUDIO] ♪") == ""

        # Barge-in stop clears TTS & returns Stopped
        assert daemon.handle_transcript("ruko") == "Stopped."
        assert daemon.speaker.interrupted_count >= 1

        # Esc x2 via input_monitor fires KillSwitch; mock monotonic clock so VM uptime never breaks 0.4s yield check
        mon_clock = [50.0]
        daemon.input_monitor._time = lambda: mon_clock[0]  # type: ignore[attr-defined]
        daemon.input_monitor.handle("key_down", ESC_KEYCODE, False, now=50.0)
        daemon.input_monitor.handle("key_down", ESC_KEYCODE, False, now=50.3)
        assert daemon.killswitch.stopped is True
        mon_clock[0] = 51.0

        # Safe target click succeeds directly once >0.4s past human input
        assert "Clicked" in daemon.handle_transcript("click 1")
        assert len(clicks) == 1

        # Risky Buy Now enters AWAITING_CONFIRM until user confirms
        assert "Confirm" in daemon.handle_transcript("click Buy Now")
        assert daemon.state_machine.state == AgentState.AWAITING_CONFIRM
        assert len(clicks) == 1
        assert "Clicked" in daemon.handle_transcript("confirm")
        assert len(clicks) == 2

        # Save + replay routine executes safely
        assert "Saved routine" in daemon.handle_transcript("save routine quick as show numbers and then time")
        out = daemon.handle_transcript("run routine quick")
        assert "Showing 2 numbered controls" in out
        assert "#1:Search" in daemon.orb.last_output
    finally:
        daemon.shutdown()



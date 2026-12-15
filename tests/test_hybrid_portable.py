"""Tests for cross-platform USB portability, HybridBrain LLM fallback, system skills, and PeerBridge."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from batu.config import APIConfig, BatuConfig, HardwareConfig, STTConfig, load_config
from batu.core import AgentState, MemoryStore, PeerBridgeServer, PeerClient, StateMachine, ToolRegistry
from batu.main import BatuDaemon
from batu.router import CommandRouter, HybridBrain
from batu.stt import WhisperInt8Engine
from batu.tools import AppsWebToolkit, ClipboardTyper, FilesystemNavigator, SystemCLIToolkit, register_all_tools


def test_cross_platform_macos_and_ubuntu_tools(tmp_path: Path) -> None:
    popens: list[list[str]] = []
    runs: list[list[str]] = []

    mac_apps = AppsWebToolkit(
        BatuConfig().app_aliases,
        popen_fn=lambda argv, **_kw: (popens.append(list(argv)), SimpleNamespace())[1],
        run_fn=lambda argv, **_kw: (runs.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
        open_url_fn=lambda _u: True,
        system_name="Darwin",
    )
    assert mac_apps.open_app("brave").ok is True
    assert popens[-1] == ["open", "-a", "Brave Browser"]
    assert mac_apps.close_app("brave").ok is True
    assert runs[-1][:2] == ["osascript", "-e"]

    hotkeys: list[tuple[str, ...]] = []
    mac_typer = ClipboardTyper(
        clipboard_get=lambda: "old",
        clipboard_set=lambda _v: None,
        send_hotkey_fn=lambda *ks: hotkeys.append(ks),
        restore_delay_s=0.0,
        system_name="Darwin",
    )
    assert mac_typer.paste_text("hi mac") is True
    assert hotkeys[-1] == ("cmd", "v")
    assert mac_typer.read_clipboard().data == "old"

    nav = FilesystemNavigator(initial_dir=tmp_path)
    lin_cli = SystemCLIToolkit(
        nav,
        run_fn=lambda argv, **_kw: (runs.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
        system_name="Linux",
    )
    assert lin_cli.system_power("shutdown").ok is True
    assert runs[-1] == ["systemctl", "poweroff"]
    assert lin_cli.cancel_shutdown().ok is True
    assert runs[-1] == ["shutdown", "-c"]


def test_portable_env_and_system_notes_time_info(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=test-gem-key\nOFFLINE_MODE=0\n", encoding="utf-8")
    monkeypatch.setenv("BATU_HOME", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OFFLINE_MODE", raising=False)

    cfg = load_config(cfg_file)
    assert cfg.paths.db_path == (tmp_path / "data" / "batu_memory.db").resolve()
    assert cfg.paths.screenshots_dir == (tmp_path / "data" / "screenshots").resolve()
    assert "test-gem-key" in cfg.api.gemini_keys

    mem = MemoryStore(":memory:")
    nav = FilesystemNavigator(memory=mem, initial_dir=tmp_path)
    cli = SystemCLIToolkit(
        nav,
        memory=mem,
        screenshots_dir=tmp_path / "data" / "screenshots",
        run_fn=lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    assert "CPU" in cli.sys_info().message
    assert cli.tell_time().ok is True
    assert "Saved note #1" in cli.take_note("buy USB pen drive").message
    assert "buy USB pen drive" in cli.list_notes().message
    shot = cli.take_screenshot()
    assert shot.ok is True and "Screenshot saved" in shot.message
    mem.close()


def test_hybrid_brain_local_recovery_cloud_fallback_and_qa(tmp_path: Path) -> None:
    clk = [100.0]
    mem = MemoryStore(":memory:")
    reg = ToolRegistry(memory=mem)
    cfg = BatuConfig()
    register_all_tools(reg, cfg, memory=mem)

    calls: list[str] = []

    def fake_post(url: str, _payload: dict, _headers: dict, _t: float) -> dict:
        calls.append(url)
        if "11434" in url:
            raise OSError("Ollama not running")
        if "groq.com" in url:
            raise urllib.error.HTTPError(url, 429, "Rate limit", {}, None)  # type: ignore[arg-type]
        if "generativelanguage" in url:
            return {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "steps": [
                                    {"tool": "take_note", "args": {"text": "test cloud"}},
                                    {"tool": "invalid_invented_tool", "args": {}},
                                ],
                                "say": "Saved your note.",
                            })
                        }]
                    }
                }]
            }
        raise OSError("Unexpected URL")

    brain = HybridBrain(
        APIConfig(
            hybrid_enabled=True,
            offline_mode=False,
            groq_keys=("gk-1",),
            gemini_keys=("gm-1",),
        ),
        CommandRouter(),
        cfg.app_aliases,
        http_post_fn=fake_post,
        time_fn=lambda: clk[0],
    )

    # 1. Zero-ms offline STT recovery catches misheard 'breva' -> brave & 'turn off my vscode'
    rec1 = brain.resolve("with close breva", reg)
    assert rec1.kind == "plan" and rec1.steps[0].tool == "close_app" and rec1.steps[0].args["name"] == "brave"
    assert CommandRouter().route("turn off my vscode").steps[0].tool == "close_app"
    assert CommandRouter().route("sleep").mode_delta == "SLEEP"
    assert CommandRouter().route("turn down").steps[0].args["action"] == "volume_down"

    # 2. Ollama down -> Groq 429 -> Gemini succeeds and strips invalid tool names
    dec = brain.resolve("please remember test cloud for me", reg)
    assert dec.kind == "plan" and dec.provider == "gemini"
    assert len(dec.steps) == 1 and dec.steps[0].tool == "take_note"
    assert dec.say == "Saved your note."

    # 3. Ollama stays backed off for 60s (no repeated timeouts)
    calls.clear()
    brain._http_post = lambda u, *_a: (  # type: ignore[method-assign]
        calls.append(u),
        {"candidates": [{"content": {"parts": [{"text": '{"steps": [], "say": "Paris is the capital of France."}'}]}}]},
    )[1]
    ans = brain.resolve("what is the capital of France?", reg)
    assert ans.kind == "answer" and "Paris" in ans.say
    assert not any("11434" in u for u in calls)
    mem.close()


def test_peer_bridge_token_auth_and_usb_launchers(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    for script in ("start_batu.cmd", "start_batu.sh", "start_batu.command"):
        assert (root / script).is_file(), f"Missing USB launcher: {script}"
    assert "BATU_HOME" in (root / "start_batu.sh").read_text(encoding="utf-8")

    received: list[str] = []
    srv = PeerBridgeServer(
        on_command=lambda cmd: (received.append(cmd), f"Executed: {cmd}")[1],
        get_status=lambda: {"state": "COMMAND"},
        bind_host="127.0.0.1",
        port=0,
        token="secret-usb-token",
    )
    port = srv.start()
    try:
        # Wrong token rejected with 403
        bad = PeerClient({"remote": f"http://127.0.0.1:{port}"}, token="wrong")
        ok_bad, _ = bad.send_command("remote", "tell me the time")
        assert ok_bad is False and received == []

        # Valid token succeeds
        client = PeerClient({"remote": f"http://127.0.0.1:{port}"}, token="secret-usb-token")
        ok_good, reply = client.send_command("remote", "tell me the time")
        assert ok_good is True and "Executed: tell me the time" in reply
        assert received == ["tell me the time"]
    finally:
        srv.stop()


def test_daemon_hybrid_qa_and_system_tools(tmp_path: Path) -> None:
    cfg = BatuConfig()
    mem = MemoryStore(":memory:")
    fake_stt = WhisperInt8Engine(tmp_path, "tiny.en", STTConfig(), HardwareConfig(),
                                 model_factory=lambda *a, **kw: SimpleNamespace(transcribe=lambda *x, **y: ([], None)))
    fake_brain = HybridBrain(
        APIConfig(hybrid_enabled=True, offline_mode=False, gemini_keys=("k1",)),
        CommandRouter(),
        cfg.app_aliases,
        http_post_fn=lambda *_a: {"candidates": [{"content": {"parts": [{"text": '{"steps": [], "say": "Hello from hybrid brain."}'}]}}]},
    )
    daemon = BatuDaemon(cfg, headless=True, memory=mem, stt=fake_stt, brain=fake_brain)
    try:
        daemon.state_machine.wake()
        assert "Saved note #1" in daemon.handle_transcript("take note buy adapters")
        assert "buy adapters" in daemon.handle_transcript("list notes")
        assert daemon.handle_transcript("tell me about quantum computing") == "Hello from hybrid brain."
    finally:
        daemon.shutdown()

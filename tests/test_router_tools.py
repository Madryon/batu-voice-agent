"""Commit 5 tests: command router chaining, clipboard typing, apps/web URLs, filesystem, and CLI safety."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from batu.config import BatuConfig
from batu.core import AgentState, MemoryStore, StateMachine, ToolRegistry
from batu.router import CommandRouter
from batu.tools import AppsWebToolkit, ClipboardTyper, FilesystemNavigator, SystemCLIToolkit, register_all_tools


def test_router_chaining_fuzzy_and_tier_precedence() -> None:
    router = CommandRouter()
    chain = router.route("open downloads and then open terminal here")
    assert chain.kind == "steps" and len(chain.steps) == 2
    assert chain.steps[0].tool == "fs_goto" and chain.steps[0].args["target"] == "downloads"
    assert chain.steps[1].tool == "dev_cli" and chain.steps[1].args["action"] == "open_terminal"

    chain2 = router.route("go to desktop and then list files")
    assert chain2.kind == "steps" and len(chain2.steps) == 2
    assert chain2.steps[0].tool == "fs_goto" and chain2.steps[0].args["target"] == "desktop"
    assert chain2.steps[1].tool == "dev_cli" and chain2.steps[1].args["action"] == "list_files"

    yt = router.route("open youtube and search lofi beats")
    assert yt.steps[0].tool == "web_search"
    assert yt.steps[0].args == {"engine": "youtube", "query": "lofi beats"}

    pwr = router.route("shut down pc")
    assert pwr.steps[0].tool == "system_power" and pwr.steps[0].args["action"] == "shutdown"

    raw = router.route("run command git log -n 2")
    assert raw.steps[0].tool == "raw_cli" and raw.steps[0].args["cmd"] == "git log -n 2"

    fuzzy = router.route("git statis")
    assert fuzzy.steps[0].tool == "dev_cli" and fuzzy.steps[0].args["action"] == "git_status"


def test_clipboard_typer_pastes_and_restores_prior_clipboard() -> None:
    clip = ["original clipboard text"]
    hotkeys: list[tuple[str, ...]] = []
    typer = ClipboardTyper(
        clipboard_get=lambda: clip[0],
        clipboard_set=lambda v: clip.__setitem__(0, v),
        send_hotkey_fn=lambda *ks: hotkeys.append(ks),
        restore_delay_s=0.0,
    )
    ok = typer.paste_text("Hello world")
    assert ok is True
    assert hotkeys == [("ctrl", "v")]
    assert clip[0] == "original clipboard text"


def test_tools_filesystem_web_search_and_safety_gates(tmp_path: Path) -> None:
    mem = MemoryStore(":memory:")
    reg = ToolRegistry(memory=mem)
    sm = StateMachine(initial_state=AgentState.COMMAND, confirm_timeout_s=5.0)
    urls: list[str] = []
    ran: list[tuple[list[str], dict[str, object]]] = []

    sub = tmp_path / "MyProject"
    sub.mkdir()
    script = sub / "hello.py"
    script.write_text("print('hi')", encoding="utf-8")

    nav = FilesystemNavigator(memory=mem, initial_dir=tmp_path, index_roots=[str(tmp_path)])
    apps = AppsWebToolkit(BatuConfig().app_aliases, open_url_fn=lambda u: (urls.append(u), True)[1],
                          run_fn=lambda argv, **kw: (ran.append((list(argv), kw)), SimpleNamespace(returncode=0, stdout="ok", stderr=""))[1])
    cli = SystemCLIToolkit(nav, run_fn=lambda argv, **kw: (ran.append((list(argv), kw)), SimpleNamespace(returncode=0, stdout="## main", stderr=""))[1])
    register_all_tools(reg, BatuConfig(), memory=mem, apps_web=apps, navigator=nav, system_cli=cli)

    assert reg.execute_or_gate("fs_open_folder", {"name": "myprojct"}, sm).ok is True
    assert nav.current_dir == sub.resolve()

    find_res = reg.execute_or_gate("fs_find", {"query": "hello"}, sm)
    assert find_res.ok and "hello.py" in find_res.message

    web_res = reg.execute_or_gate("web_search", {"engine": "youtube", "query": "python tips"}, sm)
    assert web_res.ok and urls[-1] == "https://www.youtube.com/results?search_query=python+tips"

    # Destructive raw CLI requires confirmation & never uses shell=True
    gate_res = reg.execute_or_gate("raw_cli", {"cmd": "echo hello"}, sm)
    assert gate_res.ok is False and sm.state == AgentState.AWAITING_CONFIRM and "echo hello" in gate_res.message
    conf_res = reg.confirm_pending(sm)
    assert conf_res.ok is True
    assert ran[-1][0] == ["echo", "hello"] and ran[-1][1].get("shell") is False

    # Destructive power gated; cancel_shutdown executes immediately
    assert reg.execute_or_gate("system_power", {"action": "shutdown"}, sm).ok is False
    assert sm.state == AgentState.AWAITING_CONFIRM
    sm.resolve_confirmation(False)
    assert reg.execute_or_gate("cancel_shutdown", {}, sm).ok is True
    assert ran[-1][0] == ["shutdown", "/a"] and ran[-1][1].get("shell") is False
    mem.close()

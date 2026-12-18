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
                          run_fn=lambda argv, **kw: (ran.append((list(argv), kw)), SimpleNamespace(returncode=0, stdout="ok", stderr=""))[1],
                          system_name="Windows")
    cli = SystemCLIToolkit(nav, run_fn=lambda argv, **kw: (ran.append((list(argv), kw)), SimpleNamespace(returncode=0, stdout="## main", stderr=""))[1],
                           system_name="Windows")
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


def test_router_filler_browser_sites_and_close_variants() -> None:
    router = CommandRouter()

    for phrase, expected_tool, expected_arg_key, expected_val in (
        ("can you open youtube?", "open_app", "name", "youtube"),
        ("i said open brave", "open_app", "name", "brave"),
        ("like, can you open graves?", "open_app", "name", "graves"),
        ("now, close setting", "close_app", "name", "setting"),
        ("uh, exit VS code", "close_app", "name", "VS code"),
        ("close claude", "close_app", "name", "claude"),
        ("close antigravity", "close_app", "name", "antigravity"),
        ("open browser and search youtube", "open_app", "name", "youtube"),
        ("go to browser and search python tutorials", "web_search", "query", "python tutorials"),
        ("open brave and search youtube for chill music", "web_search", "query", "chill music"),
        ("open any folder", "fs_show_current", None, None),
    ):
        res = router.route(phrase)
        assert res.kind == "steps", f"Failed routing: {phrase} -> {res}"
        assert res.steps[0].tool == expected_tool
        if expected_arg_key is not None:
            assert res.steps[0].args[expected_arg_key] == expected_val

    # Ensure wake/exit control sets stay intact with filler normalization
    assert router.route("hello batu").kind == "mode"
    assert router.route("exit batu").kind == "exit"


def test_apps_web_sites_pwa_close_settings_vscode_and_explorer_safety() -> None:
    urls: list[str] = []
    closed_hwnds: list[int] = []
    killed: list[list[str]] = []

    windows = [
        (101, "Claude", "Chrome_WidgetWin_1", "chrome.exe"),
        (102, "YouTube - Brave", "Chrome_WidgetWin_1", "brave.exe"),
        (103, "settings.py - Visual Studio Code", "Chrome_WidgetWin_1", "Code.exe"),
        (104, "Projects", "CabinetWClass", "explorer.exe"),
        (105, "Program Manager", "Progman", "explorer.exe"),
        (106, "Settings", "ApplicationFrameWindow", "ApplicationFrameHost.exe"),
        (107, "Antigravity - Workspace", "Chrome_WidgetWin_1", "Antigravity.exe"),
    ]
    procs_state = [
        [
            (10, "chrome.exe"),
            (11, "brave.exe"),
            (12, "Code.exe"),
            (13, "SystemSettings.exe"),
            (14, "Antigravity.exe"),
            (15, "explorer.exe"),
        ]
    ]

    def fake_run(argv: list[str], **_kw: object) -> SimpleNamespace:
        killed.append(list(argv))
        # Simulate taskkill terminating matching target image name
        if len(argv) >= 4 and "/IM" in argv:
            im = argv[argv.index("/IM") + 1].lower()
            procs_state[0] = [(pid, nm) for pid, nm in procs_state[0] if nm.lower() != im]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    apps = AppsWebToolkit(
        BatuConfig().app_aliases,
        open_url_fn=lambda u: (urls.append(u), True)[1],
        run_fn=fake_run,
        win_list_fn=lambda: windows,
        win_close_fn=lambda hwnd: (closed_hwnds.append(hwnd), True)[1],
        proc_list_fn=lambda: procs_state[0],
        sleep_fn=lambda _s: None,
    )

    # 1. Website & phonetic site open
    assert apps.open_app("youtube").ok is True
    assert urls[-1] == "https://www.youtube.com"
    assert apps.open_app("github dot com").ok is True
    assert urls[-1] == "https://github.com"

    # 2. Closing Claude PWA closes only hwnd 101, NEVER kills chrome.exe
    r_claude = apps.close_app("cloud")
    assert r_claude.ok is True
    assert closed_hwnds == [101]
    assert any(nm == "chrome.exe" for _, nm in procs_state[0])

    # 3. Closing Settings terminates SystemSettings.exe (and closes Settings window 106), leaves Code.exe untouched
    closed_hwnds.clear()
    r_settings = apps.close_app("setting")
    assert r_settings.ok is True
    assert 106 in closed_hwnds and 103 not in closed_hwnds
    assert not any(nm == "SystemSettings.exe" for _, nm in procs_state[0])
    assert any(nm == "Code.exe" for _, nm in procs_state[0])

    # 4. Closing Explorer closes ONLY folder window 104, never Progman 105 and never taskkills explorer.exe
    closed_hwnds.clear()
    r_exp = apps.close_app("explorer")
    assert r_exp.ok is True
    assert closed_hwnds == [104]
    assert not any("explorer.exe" in " ".join(cmd).lower() for cmd in killed)

    # 5. Closing VS Code and Antigravity force-kills remaining processes cleanly
    assert apps.close_app("vsc").ok is True
    assert not any(nm == "Code.exe" for _, nm in procs_state[0])
    assert apps.close_app("antigravity").ok is True
    assert not any(nm == "Antigravity.exe" for _, nm in procs_state[0])

    # 6. Truthful failure when an app is not running
    r_missing = apps.close_app("vscode")
    assert r_missing.ok is False and "not currently running" in r_missing.message.lower()

    # 7. Gemini, WhatsApp, and "close" / "close it" tracking last opened app/PWA
    windows.extend([
        (201, "(3) WhatsApp Web", "Chrome_WidgetWin_1", "brave.exe"),
        (202, "Gemini", "Chrome_WidgetWin_1", "Gemini.exe"),
    ])
    procs_state[0].append((20, "Gemini.exe"))
    closed_hwnds.clear()
    assert apps.open_app("whatsapp").ok is True
    assert apps.close_app("it").ok is True
    assert 201 in closed_hwnds

    closed_hwnds.clear()
    assert apps.open_app("gemini").ok is True
    assert apps.close_app("jamini").ok is True
    assert not any(nm == "Gemini.exe" for _, nm in procs_state[0])

    # Router checks for open/close gemini, whatsapp, close, turn off pc, voice toggle & ping
    router = CommandRouter()
    assert router.route("open gemini").steps[0].tool == "open_app"
    assert router.route("close gemini").steps[0].args["name"] == "gemini"
    assert router.route("open whatsapp").steps[0].args["name"] == "whatsapp"
    assert router.route("close").steps[0].tool == "close_app"
    assert router.route("close").steps[0].args["name"] == "it"
    assert router.route("turn off the pc").steps[0].tool == "system_power"
    assert router.route("shutdown my pc").steps[0].args["action"] == "shutdown"
    assert router.route("are you listening").kind == "ping"
    assert router.route("voice feedback off").kind == "voice_feedback"
    from batu.main import _extract_spoken_digits, _match_wake_phrase
    assert _extract_spoken_digits("1828") == "1828"
    assert _extract_spoken_digits("18 28") == "1828"
    assert _extract_spoken_digits("one eight two eight") == "1828"
    assert _extract_spoken_digits("eighteen twenty eight") == "1828"
    assert _extract_spoken_digits("yes 1828") == "1828"
    assert _match_wake_phrase("hey batu, open youtube", "hey_batu") == (True, "open youtube")
    assert _match_wake_phrase("hey jarvis", "hey_batu") == (False, "")

    # Comma / 'and' multi-command chaining & WhatsApp Web / VS Code separation
    combo = router.route("close vscode, open whatsapp")
    assert combo.kind == "steps" and len(combo.steps) == 2
    assert combo.steps[0].tool == "close_app" and combo.steps[0].args["name"] == "vscode"
    assert combo.steps[1].tool == "open_app" and combo.steps[1].args["name"] == "whatsapp"

    multi_open = router.route("open claude and open gemini")
    assert len(multi_open.steps) == 2
    assert multi_open.steps[0].args["name"] == "claude"
    assert multi_open.steps[1].args["name"] == "gemini"

    wa_web = router.route("open whatsapp web")
    assert wa_web.steps[0].tool == "open_app" and wa_web.steps[0].args["name"] == "whatsapp web"

    # Typing on screen / "type this" continuous & one-shot triggers
    assert router.route("type on screen").mode_delta == "DICTATION"
    assert router.route("type this").mode_delta == "DICTATION"
    assert router.route("stop typing on screen").mode_delta == "COMMAND"

    t1 = router.route("type this hello my friend")
    assert t1.steps[0].tool == "type_text" and t1.steps[0].args["text"] == "hello my friend"
    t2 = router.route("type this and then welcome back")
    assert t2.steps[0].tool == "type_text" and t2.steps[0].args["text"] == "welcome back"
    t3 = router.route("type on screen test message")
    assert t3.steps[0].tool == "type_text" and t3.steps[0].args["text"] == "test message"


def test_skydive_voice_commands_english_and_hinglish() -> None:
    router = CommandRouter()
    assert router.route("show numbers").steps[0].tool == "screen_numbers"
    assert router.route("numbers dikhao").steps[0].args["show"] is True
    assert router.route("hide numbers").steps[0].args["show"] is False
    assert router.route("clear drawings").steps[0].args["show"] is False
    assert router.route("screen padho").steps[0].tool == "screen_inspect"

    clk_num = router.route("click 2")
    assert clk_num.steps[0].tool == "screen_click_target" and clk_num.steps[0].args["target"] == "#2"

    clk_btn = router.route("click on the Search button")
    assert clk_btn.steps[0].tool == "screen_click_target" and clk_btn.steps[0].args["target"] == "Search"

    clk_hi = router.route("Download pe click karo")
    assert clk_hi.steps[0].tool == "screen_click_target" and clk_hi.steps[0].args["target"] == "Download"

    pt = router.route("point to Subscribe button")
    assert pt.steps[0].tool == "screen_annotate" and pt.steps[0].args["target"] == "Subscribe"

    dry_clk = router.route("dry run click Buy Now")
    assert dry_clk.steps[0].tool == "screen_click_target" and dry_clk.steps[0].args["dry_run"] is True

    sav = router.route("save routine morning as open brave and then open youtube")
    assert sav.steps[0].tool == "routine_save"
    assert sav.steps[0].args["name"] == "morning"
    assert "and then" in sav.steps[0].args["commands"]

    rn = router.route("routine morning chalao")
    assert rn.steps[0].tool == "routine_run" and rn.steps[0].args["name"] == "morning"
    assert router.route("dry run mode").kind == "dry_run"



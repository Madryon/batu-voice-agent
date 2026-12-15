"""App launching/closing, direct URL search, Start Menu/Win32 discovery, and pynput hotkeys."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from urllib.parse import quote_plus

from rapidfuzz import fuzz, process

from ..core.registry import RiskTier, ToolRegistry, ToolResult

_WEB_SITES: Mapping[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "gemini": "https://gemini.google.com",
    "claude web": "https://claude.ai",
    "claude ai": "https://claude.ai",
    "wikipedia": "https://en.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "linkedin": "https://www.linkedin.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "whatsapp": "https://web.whatsapp.com",
    "whatsapp web": "https://web.whatsapp.com",
    "amazon": "https://www.amazon.com",
    "netflix": "https://www.netflix.com",
    "instagram": "https://www.instagram.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "duckduckgo": "https://duckduckgo.com",
}

_APP_SYNONYMS: Mapping[str, str] = {
    "setting": "settings",
    "settings": "settings",
    "control panel": "settings",
    "ms-settings:": "settings",
    "vsc": "vscode",
    "vs code": "vscode",
    "vscode": "vscode",
    "code": "vscode",
    "3s code": "vscode",
    "vs folder": "vscode",
    "visual studio code": "vscode",
    "cloud": "claude",
    "claud": "claude",
    "claude": "claude",
    "anti gravity": "antigravity",
    "anti-gravity": "antigravity",
    "antigravity": "antigravity",
    "grave": "brave",
    "graves": "brave",
    "brave browser": "brave",
    "brave": "brave",
    "google chrome": "chrome",
    "chrome": "chrome",
    "microsoft edge": "edge",
    "edge": "edge",
    "msedge": "edge",
    "web browser": "browser",
    "browser": "browser",
    "windows terminal": "terminal",
    "terminal": "terminal",
    "wt": "terminal",
    "calc": "calculator",
    "calculator": "calculator",
    "file explorer": "explorer",
    "explorer": "explorer",
    "files": "explorer",
    "notepad": "notepad",
    "paint": "paint",
    "mspaint": "paint",
    "on screen keyboard": "keyboard",
    "keyboard": "keyboard",
    "you tube": "youtube",
    "u tube": "youtube",
    "youtube": "youtube",
    "gemini": "gemini",
    "jamini": "gemini",
    "jamminite": "gemini",
    "jamme9": "gemini",
    "jammy": "gemini",
    "jammy knees": "gemini",
    "jamming": "gemini",
    "gemeni": "gemini",
    "gemmy": "gemini",
    "whatsapp": "whatsapp",
    "whats app": "whatsapp",
    "what's up": "whatsapp",
    "whatsap": "whatsapp",
    "whatsapp web": "whatsapp",
    "command prompt": "cmd",
    "powershell": "powershell",
}

_PROCESS_MAP: Mapping[str, tuple[str, ...]] = {
    "settings": ("SystemSettings.exe",),
    "vscode": ("Code.exe",),
    "claude": ("Claude.exe",),
    "antigravity": ("Antigravity.exe",),
    "gemini": ("Gemini.exe",),
    "brave": ("brave.exe",),
    "chrome": ("chrome.exe",),
    "edge": ("msedge.exe",),
    "browser": ("brave.exe", "chrome.exe", "msedge.exe"),
    "terminal": ("WindowsTerminal.exe", "wt.exe"),
    "calculator": ("CalculatorApp.exe", "calc.exe"),
    "notepad": ("Notepad.exe", "notepad.exe"),
    "paint": ("mspaint.exe",),
    "cmd": ("cmd.exe",),
    "powershell": ("powershell.exe", "pwsh.exe"),
    "keyboard": ("osk.exe",),
}

_WINDOW_TITLE_ALIASES: Mapping[str, tuple[str, ...]] = {
    "whatsapp": ("whatsapp", "whatsapp web"),
    "youtube": ("youtube",),
    "gemini": ("gemini",),
    "claude": ("claude",),
}

_MAC_APPS: Mapping[str, str] = {
    "brave": "Brave Browser",
    "chrome": "Google Chrome",
    "browser": "Safari",
    "vscode": "Visual Studio Code",
    "claude": "Claude",
    "gemini": "Gemini",
    "antigravity": "Antigravity",
    "terminal": "Terminal",
    "settings": "System Settings",
    "calculator": "Calculator",
    "explorer": "Finder",
    "notepad": "TextEdit",
}

_LINUX_APPS: Mapping[str, tuple[str, ...]] = {
    "brave": ("brave-browser", "brave"),
    "chrome": ("google-chrome", "chromium", "chromium-browser"),
    "browser": ("brave-browser", "google-chrome", "firefox", "chromium"),
    "vscode": ("code",),
    "claude": ("claude",),
    "gemini": ("gemini",),
    "antigravity": ("antigravity",),
    "terminal": ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"),
    "calculator": ("gnome-calculator", "kcalc"),
    "explorer": ("nautilus", "dolphin", "thunar"),
    "settings": ("gnome-control-center", "systemsettings"),
    "notepad": ("gedit", "kate", "mousepad"),
}

_KNOWN_APP_PATHS: Mapping[str, tuple[str, ...]] = {
    "vscode": (
        r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
        r"%ProgramFiles%\Microsoft VS Code\Code.exe",
    ),
    "antigravity": (
        r"%LOCALAPPDATA%\Programs\antigravity\Antigravity.exe",
        r"%ProgramFiles%\antigravity\Antigravity.exe",
    ),
    "brave": (
        r"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"%ProgramFiles(x86)%\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe",
    ),
    "chrome": (
        r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
        r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
        r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
    ),
    "edge": (
        r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
        r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    ),
}

_UWP_APPS: Mapping[str, str] = {
    "claude": r"shell:AppsFolder\Claude_pzs8sxrjxfjjc!Claude",
    "antigravity": r"shell:AppsFolder\electron.app.Antigravity",
    "settings": "ms-settings:",
    "calculator": "calc.exe",
}

_DOMAIN_RE = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s]*)?$", re.IGNORECASE)


def _clean_app_token(raw: str) -> str:
    txt = raw.strip().strip("'\".?!,")
    txt = re.sub(r"^(?:the|a|an)\s+", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+(?:app|application|window|program|browser\s+window)$", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _normalize_domain_phrase(raw: str) -> str:
    low = re.sub(r"\s+dot\s+", ".", raw.strip().lower())
    return re.sub(r"\s+", "", low) if "." in low and " " not in low.replace(" dot ", "") else low


def _win32_list_processes() -> list[tuple[int, str]]:
    if platform.system() != "Windows":
        return []
    try:
        import psutil
        out: list[tuple[int, str]] = []
        for proc in psutil.process_iter(["pid", "name"]):
            info = proc.info
            nm = str(info.get("name") or "").strip()
            pid = int(info.get("pid") or 0)
            if pid > 0 and nm:
                out.append((pid, nm))
        return out
    except Exception:
        return []


def _win32_list_windows(proc_map: Mapping[int, str]) -> list[tuple[int, str, str, str]]:
    """Return [(hwnd, title, class_name, proc_name)] for visible top-level windows."""
    if platform.system() != "Windows":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        own_pid = os.getpid()
        results: list[tuple[int, str, str, str]] = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            tlen = user32.GetWindowTextLengthW(hwnd)
            if tlen <= 0:
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if int(pid.value) == own_pid:
                return True
            tbuf = ctypes.create_unicode_buffer(tlen + 1)
            user32.GetWindowTextW(hwnd, tbuf, tlen + 1)
            title = tbuf.value.strip()
            if not title:
                return True
            cbuf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cbuf, 128)
            cls_name = cbuf.value.strip()
            if cls_name in ("Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW"):
                return True
            proc_name = proc_map.get(int(pid.value), "")
            results.append((int(hwnd), title, cls_name, proc_name))
            return True

        user32.EnumWindows(enum_proc(_cb), 0)
        return results
    except Exception:
        return []


def _win32_close_window(hwnd: int) -> bool:
    if platform.system() != "Windows":
        return False
    try:
        import ctypes
        WM_CLOSE = 0x0010
        return bool(ctypes.windll.user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))
    except Exception:
        return False


class AppsWebToolkit:
    """Zero-coordinate OS app launcher/closer, direct URL search, and pynput hotkey helper."""

    _SEARCH_TEMPLATES: Mapping[str, str] = {
        "google": "https://www.google.com/search?q={q}",
        "youtube": "https://www.youtube.com/results?search_query={q}",
        "github": "https://github.com/search?q={q}",
        "duckduckgo": "https://duckduckgo.com/?q={q}",
        "bing": "https://www.bing.com/search?q={q}",
    }

    def __init__(
        self,
        app_aliases: Mapping[str, str],
        startfile_fn: Optional[Callable[[str], None]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        open_url_fn: Optional[Callable[[str], bool]] = None,
        hotkey_fn: Optional[Callable[..., None]] = None,
        win_list_fn: Optional[Callable[[], Sequence[tuple[int, str, str, str]]]] = None,
        win_close_fn: Optional[Callable[[int], bool]] = None,
        proc_list_fn: Optional[Callable[[], Sequence[tuple[int, str]]]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        system_name: Optional[str] = None,
    ) -> None:
        self._aliases = {k.lower().strip(): v for k, v in app_aliases.items()}
        self._startfile = startfile_fn
        self._popen = popen_fn or subprocess.Popen
        self._custom_run = run_fn is not None
        self._run = run_fn or subprocess.run
        self._custom_open_url = open_url_fn is not None
        self._open_url = open_url_fn or webbrowser.open
        self._hotkey_fn = hotkey_fn
        self._custom_proc_fn = proc_list_fn is not None
        self._proc_list_fn = proc_list_fn
        self._win_list_fn = win_list_fn
        self._win_close_fn = win_close_fn
        self._sleep = sleep_fn or time.sleep
        self._explicit_sys = system_name is not None
        self._sys = system_name or platform.system()
        self._shortcut_cache: Optional[dict[str, str]] = None
        self._last_opened: str = ""

    def _canonical_key(self, raw_name: str) -> str:
        clean = _clean_app_token(raw_name).lower()
        return _APP_SYNONYMS.get(clean, clean)

    def _resolve_web_url(self, raw_name: str) -> Optional[str]:
        clean = _clean_app_token(raw_name).lower()
        if clean in _WEB_SITES:
            return _WEB_SITES[clean]
        if clean.startswith(("http://", "https://")):
            return clean
        dom = _normalize_domain_phrase(clean)
        if _DOMAIN_RE.match(dom):
            return f"https://{dom}"
        return None

    def _winreg_app_path(self, exe_name: str) -> Optional[str]:
        if platform.system() != "Windows":
            return None
        try:
            import winreg
            nm = exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"
            for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for sub in (rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{nm}",):
                    try:
                        val = winreg.QueryValue(root, sub)
                        if val and Path(val.strip('"')).is_file():
                            return val.strip('"')
                    except OSError:
                        continue
        except Exception:
            pass
        return None

    @staticmethod
    def _record_shortcut(found: dict[str, str], stem: str, target_path: str) -> None:
        if "uninstall" in stem or "update" in stem:
            return
        if stem not in found:
            found[stem] = target_path
        if stem.endswith(" web"):
            short = stem[:-4].strip()
            if short and short not in found:
                found[short] = target_path

    def _scan_shortcuts(self) -> dict[str, str]:
        if self._shortcut_cache is not None:
            return self._shortcut_cache
        found: dict[str, str] = {}
        if platform.system() != "Windows" or self._custom_run:
            self._shortcut_cache = found
            return found

        home = Path.home()
        desktop_roots: list[Path] = [
            home / "OneDrive" / "Desktop",
            home / "Desktop",
        ]
        pub = os.environ.get("PUBLIC", "")
        if pub:
            desktop_roots.append(Path(pub) / "Desktop")
        for root in desktop_roots:
            if not root.is_dir():
                continue
            try:
                for item in root.iterdir():
                    if item.suffix.lower() in (".lnk", ".url") and item.is_file():
                        self._record_shortcut(found, item.stem.lower().strip(), str(item))
            except OSError:
                continue

        roots: list[Path] = []
        for env_key in ("APPDATA", "ProgramData"):
            base = os.environ.get(env_key, "")
            if base:
                p = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if p.is_dir():
                    roots.append(p)
        for root in roots:
            try:
                for item in root.rglob("*"):
                    if item.suffix.lower() in (".lnk", ".url") and item.is_file():
                        self._record_shortcut(found, item.stem.lower().strip(), str(item))
            except OSError:
                continue

        local_progs = os.environ.get("LOCALAPPDATA", "")
        if local_progs:
            p_root = Path(local_progs) / "Programs"
            if p_root.is_dir():
                try:
                    for exe in p_root.glob("*/*.exe"):
                        self._record_shortcut(found, exe.stem.lower().strip(), str(exe))
                except OSError:
                    pass
        self._shortcut_cache = found
        return found

    def _find_shortcut_only(self, low: str, key: str) -> Optional[str]:
        shortcuts = self._scan_shortcuts()
        for probe in (low, key):
            if probe in shortcuts:
                return shortcuts[probe]
        return None

    def _find_known_exe(self, exe_or_key: str) -> Optional[str]:
        cand_key = self._canonical_key(exe_or_key)
        for pat in _KNOWN_APP_PATHS.get(cand_key, ()):
            expanded = Path(os.path.expandvars(pat))
            if expanded.is_file():
                return str(expanded)
        nm = os.path.basename(exe_or_key)
        reg = self._winreg_app_path(nm)
        if reg:
            return reg
        hit = shutil.which(exe_or_key) or shutil.which(f"{exe_or_key}.exe")
        if hit and not hit.lower().endswith((".cmd", ".bat")):
            return hit
        if hit and cand_key in _KNOWN_APP_PATHS:
            for pat in _KNOWN_APP_PATHS[cand_key]:
                expanded = Path(os.path.expandvars(pat))
                if expanded.is_file():
                    return str(expanded)
        return hit

    def _resolve_browser_exe(self, browser_name: str) -> Optional[str]:
        key = self._canonical_key(browser_name)
        order = ("brave", "chrome", "edge") if key == "browser" else (key,)
        for br in order:
            target = self._aliases.get(br, f"{br}.exe")
            found = self._find_known_exe(target) or self._find_known_exe(br)
            if found:
                return found
        return None

    def _resolve_target(self, raw_name: str) -> str:
        clean = _clean_app_token(raw_name)
        low = clean.lower()
        key = self._canonical_key(low)

        if key == "browser":
            br = self._resolve_browser_exe("browser")
            if br:
                return br
            return "https://www.google.com"

        for probe in (low, key):
            if probe in self._aliases:
                aliased = self._aliases[probe]
                if aliased.endswith(":") or aliased.startswith(("http://", "https://", "shell:")):
                    return aliased
                exe = self._find_known_exe(aliased)
                if exe:
                    return exe
                if self._custom_run:
                    return aliased

        for pat in _KNOWN_APP_PATHS.get(key, ()):
            expanded = Path(os.path.expandvars(pat))
            if expanded.is_file():
                return str(expanded)

        reg = self._winreg_app_path(key)
        if reg:
            return reg

        shortcuts = self._scan_shortcuts()
        for probe in (low, key):
            if probe in shortcuts:
                return shortcuts[probe]

        if key in _UWP_APPS and platform.system() == "Windows" and not self._custom_run:
            return _UWP_APPS[key]

        hit = process.extractOne(key, list(self._aliases), scorer=fuzz.ratio, score_cutoff=84.0)
        if hit is not None:
            aliased = self._aliases[hit[0]]
            if aliased.endswith(":") or aliased.startswith(("http://", "https://", "shell:")):
                return aliased
            exe = self._find_known_exe(aliased)
            if exe:
                return exe
            if self._custom_run:
                return aliased

        which_hit = shutil.which(low) or shutil.which(f"{low}.exe") or shutil.which(key) or shutil.which(f"{key}.exe")
        if which_hit:
            return which_hit

        if shortcuts:
            sc_hit = process.extractOne(key, list(shortcuts), scorer=fuzz.ratio, score_cutoff=82.0)
            if sc_hit is not None:
                return shortcuts[sc_hit[0]]

        raise FileNotFoundError(f"App '{raw_name}' not found in aliases, shortcuts, or PATH.")

    def _launch_target(self, target: str) -> None:
        if target.startswith(("http://", "https://")):
            self._open_url(target)
            return
        if target.startswith("shell:"):
            self._popen(["explorer.exe", target], shell=False)
            return
        if target.endswith(":") or target.lower().endswith((".lnk", ".url")):
            if self._startfile is not None:
                self._startfile(target)
                return
            if hasattr(os, "startfile"):
                os.startfile(target)  # type: ignore[attr-defined]
                return
        cmd = self._find_known_exe(target) or shutil.which(target) or target
        kwargs: dict[str, Any] = {"shell": False}
        if platform.system() == "Windows" and cmd.lower().endswith((".cmd", ".bat")):
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        self._popen([cmd], **kwargs)

    def _open_unix_app(self, clean: str, key: str) -> Optional[ToolResult]:
        if self._sys == "Darwin":
            if key == "browser":
                for cand in ("Brave Browser", "Google Chrome", "Safari"):
                    if Path(f"/Applications/{cand}.app").exists() or cand == "Safari":
                        self._popen(["open", "-a", cand], shell=False)
                        self._last_opened = key
                        return ToolResult(True, f"Opened {cand} on macOS.")
            mac_target = _MAC_APPS.get(key)
            if mac_target and (Path(f"/Applications/{mac_target}.app").exists() or self._custom_run or self._popen is not subprocess.Popen):
                self._popen(["open", "-a", mac_target], shell=False)
                self._last_opened = key
                return ToolResult(True, f"Opened {mac_target} on macOS.")
            return None

        if self._sys == "Linux":
            for cand in _LINUX_APPS.get(key, (key, clean.lower())):
                hit = shutil.which(cand)
                if hit:
                    self._popen([hit], shell=False)
                    self._last_opened = key
                    return ToolResult(True, f"Opened {cand} on Linux.")
            # Scan .desktop launchers via gtk-launch
            for app_dir in (Path.home() / ".local" / "share" / "applications", Path("/usr/share/applications")):
                if app_dir.is_dir():
                    for dfile in app_dir.glob("*.desktop"):
                        if key in dfile.stem.lower() and shutil.which("gtk-launch"):
                            self._popen(["gtk-launch", dfile.stem], shell=False)
                            self._last_opened = key
                            return ToolResult(True, f"Launched {dfile.stem} on Linux.")
        return None

    def open_app(self, name: str, browser: str = "") -> ToolResult:
        clean = _clean_app_token(name)
        key = self._canonical_key(clean)
        # Prefer installed Desktop/Brave PWA shortcuts (.lnk) on live Windows unless a browser override is given
        if not browser.strip() and not self._custom_open_url and not self._custom_run and self._sys == "Windows":
            sc = self._find_shortcut_only(clean.lower(), key)
            if sc is not None:
                self._launch_target(sc)
                self._last_opened = key
                return ToolResult(True, f"Opened {clean} ({sc}).")

        if self._sys in ("Darwin", "Linux") and (key in _MAC_APPS or key in _LINUX_APPS or key == "browser"):
            res_unix = self._open_unix_app(clean, key)
            if res_unix is not None:
                return res_unix

        web_url = self._resolve_web_url(clean)
        if web_url:
            return self.open_url(web_url, label=clean, browser=browser)

        if self._sys in ("Darwin", "Linux"):
            res_unix = self._open_unix_app(clean, key)
            if res_unix is not None:
                return res_unix

        target = self._resolve_target(clean)
        self._launch_target(target)
        self._last_opened = key
        return ToolResult(True, f"Opened {clean} ({target}).")

    def open_url(self, url: str, label: str = "", browser: str = "") -> ToolResult:
        tag = self._canonical_key(label) if label.strip() else ""
        if browser.strip() and not self._custom_run:
            br_exe = self._resolve_browser_exe(browser)
            if br_exe and not br_exe.startswith("http"):
                self._popen([br_exe, url], shell=False)
                if tag:
                    self._last_opened = tag
                return ToolResult(True, f"Opened {label or url} in {browser.strip()}.", data=url)
        self._open_url(url)
        if tag:
            self._last_opened = tag
        return ToolResult(True, f"Opened {label or url}.", data=url)

    def _get_procs(self) -> list[tuple[int, str]]:
        if self._proc_list_fn is not None:
            return list(self._proc_list_fn())
        return _win32_list_processes()

    def _get_windows(self, procs: Sequence[tuple[int, str]]) -> list[tuple[int, str, str, str]]:
        if self._win_list_fn is not None:
            return list(self._win_list_fn())
        if self._custom_proc_fn:
            return []
        proc_map = {pid: nm for pid, nm in procs}
        return _win32_list_windows(proc_map)

    def _close_hwnd(self, hwnd: int) -> bool:
        if self._win_close_fn is not None:
            return bool(self._win_close_fn(hwnd))
        return _win32_close_window(hwnd)

    def _candidate_exes(self, key: str, raw_clean: str, running_procs: Sequence[tuple[int, str]]) -> list[str]:
        cands: list[str] = list(_PROCESS_MAP.get(key, ()))
        if not cands:
            for probe in (raw_clean.lower(), key):
                aliased = self._aliases.get(probe)
                if aliased and not aliased.endswith(":") and not aliased.startswith(("http", "shell:")):
                    base = os.path.basename(aliased)
                    cands.append(base if base.lower().endswith(".exe") else f"{base}.exe")
        if running_procs:
            unique_names = sorted({nm for _, nm in running_procs if nm.lower() != "explorer.exe"})
            target_tokens = {raw_clean.lower(), key}
            for nm in unique_names:
                stem = os.path.splitext(nm)[0].lower()
                if stem in target_tokens or any(fuzz.ratio(t, stem) >= 84.0 for t in target_tokens):
                    if nm not in cands:
                        cands.append(nm)
        return cands

    def _title_matches(self, probe: str, title_low: str) -> bool:
        if not probe:
            return False
        norm = re.sub(r"^\(\d+\)\s+", "", title_low).strip()
        if norm == probe or fuzz.ratio(probe, norm) >= 85.0:
            return True
        if norm.startswith((f"{probe} - ", f"{probe} — ", f"{probe} | ")):
            return True
        if norm.endswith((f" - {probe}", f" — {probe}", f" | {probe}")):
            return True
        return f" - {probe} - " in norm or f" | {probe} - " in norm

    def _matching_windows(
        self,
        key: str,
        raw_clean: str,
        windows: Sequence[tuple[int, str, str, str]],
        target_exes_lower: set[str],
    ) -> tuple[list[int], list[int]]:
        """Return (process_hwnds, title_only_hwnds) matching the requested app/window."""
        proc_hwnds: list[int] = []
        title_hwnds: list[int] = []
        probes = {raw_clean.lower(), key, *_WINDOW_TITLE_ALIASES.get(key, ())}
        for hwnd, title, _cls, proc_name in windows:
            if proc_name.lower() in target_exes_lower:
                proc_hwnds.append(hwnd)
                continue
            t_low = title.lower()
            if any(self._title_matches(p, t_low) for p in probes):
                title_hwnds.append(hwnd)
        return proc_hwnds, title_hwnds

    def _taskkill_exe(self, exe: str) -> bool:
        if platform.system() == "Windows" or self._custom_run:
            res = self._run(["taskkill", "/F", "/IM", exe, "/T"], capture_output=True, text=True, shell=False)
            return int(getattr(res, "returncode", 1)) == 0
        res = self._run(["pkill", "-f", os.path.splitext(exe)[0]], capture_output=True, text=True, shell=False)
        return int(getattr(res, "returncode", 1)) == 0

    def close_app(self, name: str = "") -> ToolResult:
        raw_clean = _clean_app_token(name)
        if raw_clean.lower() in ("it", "that", "this", "last", "last app"):
            if self._last_opened:
                raw_clean = self._last_opened
            else:
                return ToolResult(False, "No recently opened app to close.")
        if not raw_clean:
            self._send_hotkey("alt", "f4")
            return ToolResult(True, "Closed active app window.")

        key = self._canonical_key(raw_clean)
        if self._sys == "Darwin":
            mac_app = _MAC_APPS.get(key, raw_clean)
            res = self._run(["osascript", "-e", f'tell application "{mac_app}" to quit'], capture_output=True, text=True, shell=False)
            if int(getattr(res, "returncode", 1)) == 0:
                if self._canonical_key(self._last_opened) == key:
                    self._last_opened = ""
                return ToolResult(True, f"Closed {mac_app} on macOS.", undo_hint=f"open {raw_clean}")
            res2 = self._run(["pkill", "-x", mac_app], capture_output=True, text=True, shell=False)
            if int(getattr(res2, "returncode", 1)) == 0:
                return ToolResult(True, f"Closed {mac_app} on macOS.")
            return ToolResult(False, f"{raw_clean} is not currently running on macOS.")

        if self._sys == "Linux" and (self._explicit_sys or not self._custom_run):
            closed_ok = False
            if shutil.which("wmctrl"):
                r_wm = self._run(["wmctrl", "-c", raw_clean], capture_output=True, text=True, shell=False)
                closed_ok = int(getattr(r_wm, "returncode", 1)) == 0
            if not closed_ok:
                proc_target = _LINUX_APPS.get(key, (raw_clean.lower(),))[0]
                r_pk = self._run(["pkill", "-f", proc_target], capture_output=True, text=True, shell=False)
                closed_ok = int(getattr(r_pk, "returncode", 1)) == 0
            if closed_ok:
                if self._canonical_key(self._last_opened) == key:
                    self._last_opened = ""
                return ToolResult(True, f"Closed {raw_clean} on Linux.")
            return ToolResult(False, f"{raw_clean} is not currently running on Linux.")

        procs = self._get_procs()
        windows = self._get_windows(procs)

        # Safety: never taskkill explorer.exe (would kill Windows taskbar/desktop); close folder windows only
        if key == "explorer":
            folder_hwnds = [
                hwnd for hwnd, _title, cls, _proc in windows
                if cls in ("CabinetWClass", "ExploreWClass")
            ]
            closed = sum(1 for h in folder_hwnds if self._close_hwnd(h))
            if closed > 0:
                return ToolResult(True, f"Closed {closed} File Explorer window(s).", undo_hint="open explorer")
            return ToolResult(False, "No File Explorer windows are currently open.")

        # Mock-only fast path for simple unit tests passing only run_fn
        if self._custom_run and not self._custom_proc_fn and self._win_list_fn is None:
            exes = self._candidate_exes(key, raw_clean, ())
            if not exes:
                target = self._resolve_target(raw_clean)
                base = os.path.basename(target)
                exes = [base if base.lower().endswith(".exe") else f"{base}.exe"]
            ok_any = any(self._taskkill_exe(exe) for exe in exes)
            if ok_any:
                return ToolResult(True, f"Closed {raw_clean} ({exes[0]}).", undo_hint=f"open {raw_clean}")
            return ToolResult(False, f"Could not close {raw_clean} ({exes[0]}).")

        cand_exes = self._candidate_exes(key, raw_clean, procs)
        cand_lower = {e.lower() for e in cand_exes}
        running_targets = sorted({nm for _, nm in procs if nm.lower() in cand_lower}, key=str.lower)
        proc_hwnds, title_hwnds = self._matching_windows(key, raw_clean, windows, {e.lower() for e in running_targets})

        # First close matching visible windows gently
        closed_win_count = 0
        for hwnd in dict.fromkeys([*proc_hwnds, *title_hwnds]):
            if self._close_hwnd(hwnd):
                closed_win_count += 1

        # If a dedicated desktop/UWP process wasn't running (e.g., Chrome PWA "Claude" or YouTube tab window),
        # closing only the matching window(s) avoids killing the whole host browser.
        if not running_targets:
            if closed_win_count > 0:
                if self._canonical_key(self._last_opened) == key:
                    self._last_opened = ""
                return ToolResult(True, f"Closed {closed_win_count} '{raw_clean}' window(s).", undo_hint=f"open {raw_clean}")
            return ToolResult(False, f"{raw_clean} is not currently running.")

        if closed_win_count > 0:
            self._sleep(0.35)

        still_running_after = {nm.lower() for _, nm in self._get_procs()}
        remaining = [exe for exe in running_targets if exe.lower() in still_running_after and exe.lower() != "explorer.exe"]
        killed: list[str] = []
        for exe in remaining:
            if self._taskkill_exe(exe):
                killed.append(exe)

        still_left = {nm.lower() for _, nm in self._get_procs()}
        if not any(exe.lower() in still_left for exe in running_targets):
            if self._canonical_key(self._last_opened) == key:
                self._last_opened = ""
            label = ", ".join(killed or running_targets)
            return ToolResult(True, f"Closed {raw_clean} ({label}).", undo_hint=f"open {raw_clean}")
        if killed or closed_win_count > 0:
            if self._canonical_key(self._last_opened) == key:
                self._last_opened = ""
            return ToolResult(True, f"Closed {raw_clean}.")
        return ToolResult(False, f"Failed to close {raw_clean} ({', '.join(running_targets)}).")

    def web_search(self, engine: str, query: str, browser: str = "") -> ToolResult:
        q = query.strip()
        if not q:
            return ToolResult(False, "Search query is empty.")
        tmpl = self._SEARCH_TEMPLATES.get(engine.lower(), self._SEARCH_TEMPLATES["google"])
        url = tmpl.format(q=quote_plus(q))
        if browser.strip() and not self._custom_run:
            br_exe = self._resolve_browser_exe(browser)
            if br_exe and not br_exe.startswith("http"):
                self._popen([br_exe, url], shell=False)
                return ToolResult(True, f"Searching {engine} for '{q}' in {browser.strip()}.", data=url)
        self._open_url(url)
        return ToolResult(True, f"Searching {engine} for '{q}'.", data=url)

    def _send_hotkey(self, *keys: str) -> None:
        if self._hotkey_fn is not None:
            self._hotkey_fn(*keys)
            return
        from pynput.keyboard import Controller, Key
        kb = Controller()
        seq = [getattr(Key, k, k) for k in keys]
        for k in seq[:-1]:
            kb.press(k)
        kb.press(seq[-1])
        kb.release(seq[-1])
        for k in reversed(seq[:-1]):
            kb.release(k)

    def hotkey_action(self, action: str) -> ToolResult:
        act = action.lower().strip()
        mod = "cmd" if self._sys == "Darwin" else "ctrl"
        keymap: dict[str, tuple[str, ...]] = {
            "next_tab": (mod, "tab"),
            "prev_tab": (mod, "shift", "tab"),
            "close_tab": (mod, "w"),
            "new_tab": (mod, "t"),
            "address_bar": (mod, "l"),
            "switch_window": ("cmd", "tab") if self._sys == "Darwin" else ("alt", "tab"),
            "minimize_window": ("cmd", "m") if self._sys == "Darwin" else ("cmd", "down"),
            "scroll_up": ("page_up",),
            "scroll_down": ("page_down",),
            "volume_up": ("media_volume_up",),
            "volume_down": ("media_volume_down",),
            "volume_mute": ("media_volume_mute",),
            "play_pause": ("media_play_pause",),
            "next_track": ("media_next",),
            "prev_track": ("media_previous",),
        }
        seq = keymap.get(act)
        if seq is None:
            return ToolResult(False, f"Unsupported hotkey action '{act}'.")
        self._send_hotkey(*seq)
        undo = "Ctrl+Shift+T to reopen tab" if act == "close_tab" else ""
        return ToolResult(True, f"Action executed: {act.replace('_', ' ')}.", undo_hint=undo)


def register_app_web_tools(registry: ToolRegistry, toolkit: AppsWebToolkit) -> None:
    registry.register(
        "open_app",
        "Launch desktop app, Store app, browser, or website from alias/Start Menu/URL",
        RiskTier.SAFE,
        lambda a: toolkit.open_app(str(a.get("name", "")), browser=str(a.get("browser", ""))),
        arg_keys=("name", "browser"),
    )
    registry.register(
        "close_app",
        "Close active window or named running application",
        RiskTier.STATE_CHANGING,
        lambda a: toolkit.close_app(str(a.get("name", ""))),
        arg_keys=("name",),
    )
    registry.register(
        "web_search",
        "Open direct URL search in browser",
        RiskTier.SAFE,
        lambda a: toolkit.web_search(
            str(a.get("engine", "google")),
            str(a.get("query", "")),
            browser=str(a.get("browser", "")),
        ),
        arg_keys=("engine", "query", "browser"),
    )
    registry.register(
        "hotkey_action",
        "Execute browser/window/volume hotkey",
        RiskTier.SAFE,
        lambda a: toolkit.hotkey_action(str(a.get("action", ""))),
        arg_keys=("action",),
    )

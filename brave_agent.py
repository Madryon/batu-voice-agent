#!/usr/bin/env python3
"""Brave Private-with-Tor Agent & Encrypted Account/Login Assistant (Python).

Why Python:
    Python + Playwright + cryptography are already configured in this workspace,
    providing deterministic CDP control of Brave (--tor Private Window), native
    AES-256-GCM vault encryption, and zero extra runtime overhead.

Usage:
    1. Run: python brave_agent.py
    2. Inspect environment: python brave_agent.py --doctor
    3. Self-test vault, form detector & commands: python brave_agent.py --selftest

Safety & Gates:
    - Never bypasses CAPTCHAs, Cloudflare checks, or email/SMS OTP verification.
    - Detects those gates in the live page, pauses automation, and tells you
      step-by-step what to complete directly in the Brave Private-with-Tor window.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import getpass
import importlib
import importlib.util
import json
import logging
import logging.handlers
import os
import platform
import queue
import re
import secrets
import shutil
import signal
import socket
import string
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence, TypeVar
from urllib.parse import quote_plus, urlparse

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
TOR_PROFILE_DIR = DATA_DIR / "brave_tor_profile"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
VAULT_PATH = DATA_DIR / "vault.enc"

EXIT_OK, EXIT_RUNTIME, EXIT_STARTUP = 0, 1, 2


def say(msg: str = "") -> None:
    """Print user-facing output cleanly."""
    print(msg, flush=True)


def say_error(msg: str) -> None:
    """Print user-facing error cleanly."""
    print(f"Error: {msg}", file=sys.stderr, flush=True)


# =============================================================================
# 1. EXCEPTIONS & CONFIGURATION
# =============================================================================
class BraveAgentError(Exception):
    """Base error for Brave agent."""


class ConfigError(BraveAgentError):
    """Missing Brave executable, bad path, or missing package."""


class VaultError(BraveAgentError):
    """Encrypted credential vault failure or wrong passphrase."""


class BrowserError(BraveAgentError):
    """Brave / CDP / Playwright error."""


@dataclass(frozen=True)
class BraveConfig:
    """Runtime settings for Brave Private-with-Tor agent."""
    use_tor: bool = True
    tor_wait_s: float = 45.0
    action_timeout_ms: int = 8000
    nav_timeout_ms: int = 30000
    call_timeout_s: float = 60.0
    profile_dir: Path = TOR_PROFILE_DIR
    screenshots_dir: Path = SCREENSHOTS_DIR
    vault_path: Path = VAULT_PATH
    log_dir: Path = LOGS_DIR
    default_search: str = "https://duckduckgo.com/?q={query}"
    sites: Mapping[str, str] = field(default_factory=lambda: {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "github": "https://github.com",
        "reddit": "https://www.reddit.com",
        "proton": "https://account.proton.me",
        "wikipedia": "https://www.wikipedia.org",
        "duckduckgo": "https://duckduckgo.com",
        "stack overflow": "https://stackoverflow.com",
        "x": "https://x.com",
        "linkedin": "https://www.linkedin.com",
    })


def find_brave_executable() -> Optional[Path]:
    """Locate the Brave browser executable on Windows, macOS, or Linux."""
    for name in ("brave", "brave-browser", "brave-browser-stable"):
        hit = shutil.which(name)
        if hit:
            return Path(hit)
    system = platform.system()
    candidates: list[Path] = []
    if system == "Windows":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        candidates = [
            Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
            Path(r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"),
            local_app / r"BraveSoftware\Brave-Browser\Application\brave.exe",
        ]
    elif system == "Darwin":
        candidates = [Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")]
    else:
        candidates = [
            Path("/usr/bin/brave-browser"),
            Path("/usr/bin/brave"),
            Path("/snap/bin/brave"),
        ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def domain_key(url_or_site: str) -> str:
    """Normalize a site name or URL into a canonical lowercase vault lookup key."""
    s = url_or_site.strip().lower()
    if "://" in s:
        host = urlparse(s).netloc.lower()
    else:
        host = s.split("/")[0]
    host = host.split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def ensure_http_url(url: str) -> str:
    """Ensure URL is http(s) with non-empty host."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise BrowserError("Only http:// and https:// URLs are allowed.")
    return url


# =============================================================================
# 2. ENCRYPTED CREDENTIAL VAULT (AES-256-GCM + PBKDF2-HMAC-SHA256)
# =============================================================================
_SALT_LEN = 16
_NONCE_LEN = 12
_PBKDF2_ITERS = 310_000


def generate_strong_password(length: int = 16) -> str:
    """Generate a high-entropy password containing upper, lower, digits, and symbols."""
    length = max(12, length)
    up = string.ascii_uppercase
    lo = string.ascii_lowercase
    dg = string.digits
    sy = "!@#$%^&*-_=+"
    pool = up + lo + dg + sy
    chars = [
        secrets.choice(up),
        secrets.choice(lo),
        secrets.choice(dg),
        secrets.choice(sy),
    ] + [secrets.choice(pool) for _ in range(length - 4)]
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def generate_username(prefix: str = "user") -> str:
    """Generate a clean unique username handle starting with a letter."""
    clean = re.sub(r"[^a-z]", "", prefix.lower())[:12] or "user"
    suffix = secrets.token_hex(3)
    return f"{clean}_{suffix}"


@dataclass(frozen=True)
class CredentialEntry:
    """Stored account record inside the encrypted vault."""
    site_key: str
    url: str
    username: str
    email: str
    password: str
    created_at: str
    updated_at: str
    notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "site_key": self.site_key,
            "url": self.url,
            "username": self.username,
            "email": self.email,
            "password": self.password,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CredentialEntry":
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        return cls(
            site_key=str(raw.get("site_key", "")).lower(),
            url=str(raw.get("url", "")),
            username=str(raw.get("username", "")),
            email=str(raw.get("email", "")),
            password=str(raw.get("password", "")),
            created_at=str(raw.get("created_at", now)),
            updated_at=str(raw.get("updated_at", now)),
            notes=str(raw.get("notes", "")),
        )


class VaultStore:
    """AES-256-GCM encrypted local credential storage at data/vault.enc."""

    def __init__(self, path: Optional[Path], passphrase: str) -> None:
        if not passphrase:
            raise VaultError("Vault passphrase cannot be empty.")
        self._path = path
        self._passphrase = passphrase
        self._entries: dict[str, CredentialEntry] = {}
        self._lock = threading.RLock()
        if path is not None and path.exists():
            self._load()

    @staticmethod
    def _derive_key(passphrase: str, salt: bytes) -> bytes:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(), length=32, salt=salt, iterations=_PBKDF2_ITERS,
        )
        return kdf.derive(passphrase.encode("utf-8"))

    def _load(self) -> None:
        assert self._path is not None
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:
            raise ConfigError("Missing package 'cryptography'. Install with: pip install cryptography") from exc
        try:
            blob = self._path.read_bytes()
            if len(blob) < _SALT_LEN + _NONCE_LEN + 16:
                raise VaultError("Vault file is corrupted or truncated.")
            salt = blob[:_SALT_LEN]
            nonce = blob[_SALT_LEN:_SALT_LEN + _NONCE_LEN]
            ct = blob[_SALT_LEN + _NONCE_LEN:]
            key = self._derive_key(self._passphrase, salt)
            plain = AESGCM(key).decrypt(nonce, ct, b"brave_agent_vault_v1")
            data = json.loads(plain.decode("utf-8"))
            self._entries = {
                str(k).lower(): CredentialEntry.from_dict(v)
                for k, v in data.get("accounts", {}).items()
                if isinstance(v, Mapping)
            }
        except VaultError:
            raise
        except Exception as exc:
            raise VaultError("Cannot unlock vault (wrong passphrase or damaged file).") from exc

    def _save(self) -> None:
        if self._path is None:
            return
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:
            raise ConfigError("Missing package 'cryptography'. Install with: pip install cryptography") from exc
        payload = json.dumps(
            {"version": 1, "accounts": {k: v.to_dict() for k, v in self._entries.items()}},
            ensure_ascii=False,
        ).encode("utf-8")
        salt = os.urandom(_SALT_LEN)
        nonce = os.urandom(_NONCE_LEN)
        key = self._derive_key(self._passphrase, salt)
        ct = AESGCM(key).encrypt(nonce, payload, b"brave_agent_vault_v1")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(salt + nonce + ct)
        tmp.replace(self._path)

    def upsert(self, site_key: str, url: str, username: str, email: str,
               password: str, notes: str = "") -> CredentialEntry:
        """Create or update an encrypted account record and persist cleanly."""
        key = domain_key(site_key)
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            prev = self._entries.get(key)
            entry = CredentialEntry(
                site_key=key,
                url=url or (prev.url if prev else ""),
                username=username or (prev.username if prev else ""),
                email=email or (prev.email if prev else ""),
                password=password or (prev.password if prev else ""),
                created_at=prev.created_at if prev else now,
                updated_at=now,
                notes=notes or (prev.notes if prev else ""),
            )
            self._entries[key] = entry
            self._save()
            return entry

    def find(self, query: str) -> Optional[CredentialEntry]:
        """Find credential by exact domain, prefix, or substring."""
        q = domain_key(query)
        with self._lock:
            if q in self._entries:
                return self._entries[q]
            for k, entry in self._entries.items():
                if q in k or k.split(".")[0] == q:
                    return entry
            return None

    def list_all(self) -> list[CredentialEntry]:
        """Return sorted list of saved credential entries."""
        with self._lock:
            return [self._entries[k] for k in sorted(self._entries)]

    def delete(self, query: str) -> bool:
        """Delete matching entry by domain/site key."""
        hit = self.find(query)
        if hit is None:
            return False
        with self._lock:
            self._entries.pop(hit.site_key, None)
            self._save()
            return True


# =============================================================================
# 3. LIVE FORM & GATE INSPECTOR + BRAVE TOR CDP BROWSER SERVICE
# =============================================================================
_CAPTCHA_RE = re.compile(
    r"(?:verify you are human|i['’]?m not a robot|security check|captcha|turnstile|"
    r"checking your browser|are you a robot|complete the puzzle)", re.I)
_OTP_RE = re.compile(
    r"(?:verification code|verify your email|enter the code|one[- ]time password|"
    r"2[- ]step|two[- ]factor|check your inbox|otp|confirm your email)", re.I)
_TOR_BLOCK_RE = re.compile(
    r"(?:access denied|error 1020|your ip address has been blocked|tor exit|"
    r"blocked because you are using a proxy|enable cookies and javascript)", re.I)


@dataclass(frozen=True)
class PageInspect:
    """Snapshot of visible authentication forms and human-verification gates."""
    url: str
    title: str
    has_email: bool
    has_username: bool
    has_password: bool
    password_count: int
    has_otp: bool
    captcha_detected: bool
    otp_prompt_detected: bool
    tor_blocked_hint: bool
    visible_buttons: tuple[str, ...]
    visible_links: tuple[str, ...]

    @property
    def gate_reason(self) -> Optional[str]:
        if self.captcha_detected:
            return "CAPTCHA / human-verification challenge detected on page."
        if self.has_otp or self.otp_prompt_detected:
            return "Email / SMS / 2FA verification code required."
        if self.tor_blocked_hint:
            return "Site appears to challenge/block Tor exit IP."
        return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_tor_status_text(body_text: str) -> tuple[str, str]:
    """Parse Brave Private-with-Tor newtab status: ('connected'|'connecting'|'disconnected', detail)."""
    line = re.sub(r"\s+", " ", body_text or "").strip()
    low = line.lower()
    if "tor is connecting" in low:
        m = re.search(r"tor is connecting[^0-9]*(\d+%[^.]*)", line, re.I)
        return "connecting", m.group(0)[:80] if m else "Tor is connecting..."
    if "disconnected" in low:
        return "disconnected", "Disconnected from Tor network"
    if "connected" in low or "tor" in low:
        return "connected", "Connected to Tor network"
    return "unknown", line[:80]


class BraveController:
    """Controls Brave Private-with-Tor over Playwright CDP (single worker thread only)."""

    def __init__(self, cfg: BraveConfig, logger: logging.Logger,
                 override_executable: Optional[Path] = None,
                 headless_test: bool = False) -> None:
        self._cfg = cfg
        self._log = logger
        self._override_exe = override_executable
        self._headless_test = headless_test
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._active: Any = None
        self._tor_ready = False
        self._tor_detail = "Not started"

    def start(self) -> None:
        """Start Brave with --tor (or Chromium in headless self-test) and attach CDP."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ConfigError("Missing package 'playwright'. Install with: pip install playwright") from exc

        self._pw = sync_playwright().start()
        if self._headless_test:
            self._context = self._pw.chromium.launch_persistent_context(
                user_data_dir=str(self._cfg.profile_dir), headless=True,
            )
            self._active = self._context.pages[0] if self._context.pages else self._context.new_page()
            self._tor_ready = True
            self._tor_detail = "Headless test mode"
            return

        brave = self._override_exe or find_brave_executable()
        if brave is None:
            raise ConfigError(
                "Brave Browser was not found. Install Brave from https://brave.com/download/ "
                "and verify brave.exe exists.")
        port = _pick_free_port()
        args = [
            str(brave),
            f"--user-data-dir={self._cfg.profile_dir}",
            f"--remote-debugging-port={port}",
            "--no-first-run",
            "--no-default-browser-check",
            "--tor" if self._cfg.use_tor else "--incognito",
        ]
        self._log.info("Launching Brave (%s) on CDP port %d", "--tor" if self._cfg.use_tor else "--incognito", port)
        self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        deadline = time.monotonic() + 20.0
        last_exc: Optional[Exception] = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise BrowserError("Brave exited unexpectedly on startup.")
            try:
                self._browser = self._pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}", timeout=2000)
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(0.35)
        if self._browser is None:
            raise BrowserError(f"Could not connect to Brave CDP: {last_exc}")

        self._context = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
        self._active = self._context.pages[0] if self._context.pages else self._context.new_page()
        self._active.set_default_timeout(self._cfg.action_timeout_ms)
        self._active.set_default_navigation_timeout(self._cfg.nav_timeout_ms)

        if self._cfg.use_tor:
            self._wait_tor_bootstrap()
        else:
            self._tor_ready = True
            self._tor_detail = "Brave Private Window (--incognito)"

    def _wait_tor_bootstrap(self) -> None:
        """Poll Brave's Private-with-Tor tab until Connected or tor_wait_s elapses."""
        say("Waiting for Brave Tor circuit to connect (first launch may take ~20-45s)...")
        deadline = time.monotonic() + self._cfg.tor_wait_s
        last_reported = ""
        while time.monotonic() < deadline:
            try:
                body = self._page().inner_text("body") or ""
            except Exception:
                body = ""
            state, detail = parse_tor_status_text(body)
            self._tor_detail = detail
            if detail != last_reported:
                say(f"  [Tor] {detail}")
                last_reported = detail
            if state == "connected":
                self._tor_ready = True
                return
            time.sleep(1.0)
        say("  [Tor] Still bootstrapping; continuing cleanly (pages may wait for Tor circuit).")

    def stop(self) -> None:
        """Close Playwright handles and spawned Brave process cleanly."""
        for obj, fn in ((self._browser, "close"), (self._context, "close"), (self._pw, "stop")):
            if obj is not None and not (obj is self._context and self._browser is not None):
                try:
                    getattr(obj, fn)()
                except Exception:
                    pass
        self._browser = self._context = self._pw = self._active = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def _page(self) -> Any:
        if self._context is None:
            raise BrowserError("Brave session is not open.")
        pages = [p for p in self._context.pages if not p.is_closed()]
        if self._active is None or self._active.is_closed():
            self._active = pages[-1] if pages else self._context.new_page()
            self._active.set_default_timeout(self._cfg.action_timeout_ms)
            self._active.set_default_navigation_timeout(self._cfg.nav_timeout_ms)
        return self._active

    def tor_status(self) -> tuple[bool, str]:
        return self._tor_ready, self._tor_detail

    def goto(self, url: str) -> str:
        pg = self._page()
        try:
            pg.goto(ensure_http_url(url), wait_until="domcontentloaded")
        except Exception as exc:
            text = str(exc)
            if "ERR_SOCKS" in text:
                raise BrowserError(
                    "Tor proxy is not connected yet (ERR_SOCKS_CONNECTION_FAILED). "
                    "Wait a few seconds for Tor to reach 100% or check if Tor relays are blocked on this network."
                ) from exc
            raise BrowserError(text.splitlines()[0][:160]) from exc
        return str(pg.url)

    def inspect_page(self) -> PageInspect:
        """Inspect visible login/signup fields, buttons, links, and CAPTCHA/OTP gates."""
        pg = self._page()
        raw = pg.evaluate("""() => {
            const vis = el => !!(el && (el.offsetParent !== null || el.getClientRects().length > 0));
            const inputs = Array.from(document.querySelectorAll('input, textarea')).filter(vis);
            let email = 0, user = 0, pwd = 0, otp = 0;
            for (const el of inputs) {
                const t = (el.type || '').toLowerCase();
                const meta = ((el.name || '') + ' ' + (el.id || '') + ' ' +
                              (el.placeholder || '') + ' ' + (el.getAttribute('aria-label') || '') + ' ' +
                              (el.getAttribute('autocomplete') || '')).toLowerCase();
                if (t === 'password') pwd++;
                else if (meta.includes('otp') || meta.includes('one-time-code') || meta.includes('code')) otp++;
                else if (t === 'email' || meta.includes('email')) email++;
                else if (t === 'text' && (meta.includes('user') || meta.includes('login') || meta.includes('handle') || meta.includes('id'))) user++;
            }
            const hasCaptchaDom = !!document.querySelector(
                'iframe[src*="recaptcha"], iframe[src*="hcaptcha"], iframe[src*="turnstile"], .g-recaptcha, .h-captcha, .cf-turnstile'
            );
            const texts = sel => Array.from(document.querySelectorAll(sel))
                .filter(vis).map(e => (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' '))
                .filter(Boolean).slice(0, 20);
            const body = ((document.body && document.body.innerText) || '').slice(0, 4000);
            return {
                url: location.href,
                title: document.title || '',
                email: email > 0,
                user: user > 0,
                pwd: pwd > 0,
                pwdCount: pwd,
                otp: otp > 0,
                hasCaptchaDom,
                buttons: texts('button, input[type="submit"]'),
                links: texts('a'),
                body,
            };
        }""")
        body = str(raw.get("body", ""))
        return PageInspect(
            url=str(raw.get("url", "")),
            title=str(raw.get("title", "")),
            has_email=bool(raw.get("email")),
            has_username=bool(raw.get("user")),
            has_password=bool(raw.get("pwd")),
            password_count=int(raw.get("pwdCount", 0)),
            has_otp=bool(raw.get("otp")),
            captcha_detected=bool(raw.get("hasCaptchaDom") or _CAPTCHA_RE.search(body)),
            otp_prompt_detected=bool(_OTP_RE.search(body)),
            tor_blocked_hint=bool(_TOR_BLOCK_RE.search(body)),
            visible_buttons=tuple(raw.get("buttons", ())),
            visible_links=tuple(raw.get("links", ())),
        )

    def try_click_nav(self, keywords: Sequence[str]) -> Optional[str]:
        """Click first visible link or button matching any keyword (case-insensitive)."""
        pg = self._page()
        for kw in keywords:
            pat = re.compile(rf"\b{re.escape(kw)}\b", re.I)
            for loc in (pg.get_by_role("link", name=pat, include_hidden=False),
                        pg.get_by_role("button", name=pat, include_hidden=False)):
                for i in range(min(loc.count(), 4)):
                    el = loc.nth(i)
                    try:
                        if el.is_visible():
                            lbl = (el.inner_text() or kw).strip()
                            el.click(timeout=3000)
                            return lbl[:50]
                    except Exception:
                        continue
        return None

    def fill_auth_fields(self, email: str, username: str, password: str,
                         mode: str = "login") -> list[str]:
        """Fill visible email/username/password inputs safely without auto-submitting."""
        pg = self._page()
        filled: list[str] = []
        used: set[Any] = set()

        def _fill_first(selectors: Sequence[str], value: str, label: str) -> bool:
            if not value:
                return False
            for sel in selectors:
                loc = pg.locator(sel)
                for i in range(min(loc.count(), 4)):
                    el = loc.nth(i)
                    try:
                        if not el.is_visible() or not el.is_editable():
                            continue
                        box = el.bounding_box()
                        key = (sel, box["x"], box["y"]) if box else (sel, i)
                        if any(abs(k[1] - key[1]) < 2 and abs(k[2] - key[2]) < 2 for k in used if len(k) == 3 and len(key) == 3):
                            continue
                        el.fill(value)
                        if len(key) == 3:
                            used.add(key)
                        filled.append(label)
                        return True
                    except Exception:
                        continue
            return False

        _fill_first((
            "input[type='email']", "input[name*='email' i]", "input[id*='email' i]",
            "input[autocomplete='email']", "input[placeholder*='email' i]",
        ), email or username, "email")
        _fill_first((
            "input[name*='user' i]", "input[id*='user' i]", "input[autocomplete='username']",
            "input[name='login']", "input[placeholder*='username' i]",
            "input[type='text'][name*='id' i]",
        ), username or email, "username")

        # Fill visible password inputs (supports single password on login and password + confirm on signup)
        pwd_loc = pg.locator("input[type='password']")
        pwd_filled = 0
        limit = 2 if mode == "signup" else 1
        for i in range(min(pwd_loc.count(), 4)):
            if pwd_filled >= limit:
                break
            el = pwd_loc.nth(i)
            try:
                if el.is_visible() and el.is_editable() and password:
                    el.fill(password)
                    filled.append("confirm_password" if pwd_filled == 1 else "password")
                    pwd_filled += 1
            except Exception:
                continue
        return filled

    def submit_form(self) -> Optional[str]:
        """Click primary visible Sign in / Sign up / Continue submit button."""
        pg = self._page()
        clicked = self.try_click_nav((
            "Log in", "Sign in", "Login", "Sign up", "Create account", "Register", "Continue", "Next", "Submit"
        ))
        if clicked:
            return clicked
        sub = pg.locator("button[type='submit'], input[type='submit']")
        for i in range(min(sub.count(), 3)):
            el = sub.nth(i)
            try:
                if el.is_visible():
                    el.click(timeout=3000)
                    return "submit"
            except Exception:
                continue
        pg.keyboard.press("Enter")
        return "Enter"

    def click_text(self, text: str) -> str:
        hit = self.try_click_nav((text,))
        if hit:
            return hit
        pg = self._page()
        loc = pg.get_by_text(re.compile(re.escape(text), re.I)).locator("visible=true")
        if loc.count() > 0:
            loc.first.click(timeout=3000)
            return text
        raise BrowserError(f"Could not find '{text}' on this page.")

    def click_nth(self, n: int) -> str:
        pg = self._page()
        links = pg.get_by_role("link", include_hidden=False)
        vis: list[tuple[Any, str]] = []
        for i in range(min(links.count(), 35)):
            el = links.nth(i)
            try:
                if el.is_visible():
                    txt = (el.inner_text() or "").strip()
                    if len(txt) >= 2:
                        vis.append((el, txt))
                        if len(vis) >= n:
                            break
            except Exception:
                continue
        if len(vis) < n:
            raise BrowserError(f"Only {len(vis)} visible links found.")
        el, label = vis[n - 1]
        el.click(timeout=3000)
        return label[:60]

    def type_text(self, text: str) -> None:
        self._page().keyboard.type(text, delay=15)

    def press_key(self, key: str) -> None:
        self._page().keyboard.press(key)

    def scroll_by(self, dy: int) -> None:
        self._page().evaluate("dy => window.scrollBy(0, dy)", dy)

    def back(self) -> None:
        self._page().go_back(wait_until="domcontentloaded")

    def reload(self) -> None:
        self._page().reload(wait_until="domcontentloaded")

    def new_tab(self, url: Optional[str] = None) -> str:
        pg = self._context.new_page()
        pg.set_default_timeout(self._cfg.action_timeout_ms)
        pg.set_default_navigation_timeout(self._cfg.nav_timeout_ms)
        pg.bring_to_front()
        self._active = pg
        if url:
            pg.goto(ensure_http_url(url), wait_until="domcontentloaded")
        return str(pg.url)

    def close_tab(self) -> None:
        pg = self._page()
        pages = [p for p in self._context.pages if not p.is_closed()]
        if len(pages) <= 1:
            self._active = self._context.new_page()
        pg.close()
        live = [p for p in self._context.pages if not p.is_closed()]
        if live:
            self._active = live[-1]

    def screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._page().screenshot(path=str(path))
        return path

    def read_text(self, limit: int = 800) -> str:
        txt = self._page().evaluate("() => (document.body && document.body.innerText) || ''")
        return re.sub(r"\s+", " ", str(txt)).strip()[:limit]


_STOP = object()


class BraveService:
    """Single dedicated worker thread owning Playwright CDP connection."""

    def __init__(self, cfg: BraveConfig, logger: logging.Logger,
                 headless_test: bool = False) -> None:
        self._cfg = cfg
        self._log = logger
        self._headless_test = headless_test
        self._jobs: "queue.Queue[Any]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._err: Optional[BaseException] = None

    def start(self) -> None:
        self._ready.clear()
        self._err = None
        self._thread = threading.Thread(target=self._run, name="brave-worker", daemon=True)
        self._thread.start()
        if not self._ready.wait(self._cfg.tor_wait_s + 25.0):
            raise BrowserError("Brave worker did not initialize in time.")
        if self._err is not None:
            raise self._err if isinstance(self._err, BraveAgentError) else BrowserError(str(self._err))

    def submit(self, fn: Callable[[BraveController], T]) -> T:
        if self._thread is None or not self._thread.is_alive():
            raise BrowserError("Brave browser session is not running.")
        fut: "concurrent.futures.Future[T]" = concurrent.futures.Future()
        self._jobs.put((fn, fut))
        return fut.result(timeout=self._cfg.call_timeout_s)

    def stop(self) -> None:
        t = self._thread
        if t is None:
            return
        self._jobs.put(_STOP)
        t.join(timeout=10)
        self._thread = None

    def _run(self) -> None:
        ctrl = BraveController(self._cfg, self._log, headless_test=self._headless_test)
        try:
            ctrl.start()
        except BaseException as exc:
            self._err = exc
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                job = self._jobs.get()
                if job is _STOP:
                    break
                fn, fut = job
                try:
                    fut.set_result(fn(ctrl))
                except BaseException as exc:
                    fut.set_exception(exc)
        finally:
            ctrl.stop()


# =============================================================================
# 4. SYSTEM GUIDANCE & NATURAL COMMAND ENGINE
# =============================================================================
def resolve_site_url(site: str, cfg: BraveConfig, vault: VaultStore) -> tuple[str, str]:
    """Resolve explicit URL, saved vault URL, site keyword, or domain to (site_key, http_url)."""
    raw = site.strip()
    low = raw.lower()
    if "://" in low:
        return domain_key(low), ensure_http_url(raw)
    saved = vault.find(low)
    if saved and saved.url:
        return saved.site_key, saved.url
    if low in cfg.sites:
        url = cfg.sites[low]
        return domain_key(url), url
    cleaned = re.sub(r"\s+dot\s+", ".", low).replace(" ", "")
    if "." in cleaned and re.match(r"^[a-z0-9.-]+(?:/\S*)?$", cleaned) and re.match(r"^[a-z0-9.-]+\.[a-z]{2,}$", cleaned.split("/")[0]):
        return domain_key(cleaned), "https://" + cleaned
    return domain_key(low), cfg.default_search.format(query=quote_plus(raw))


def print_system_guide(title: str, lines: Sequence[str]) -> None:
    """Display clear step-by-step 'What To Do Next' instructions."""
    say(f"\n[SYSTEM GUIDE - {title}]")
    for i, item in enumerate(lines, 1):
        say(f"  {i}. {item}")
    say("")


def mask_secret(secret: str) -> str:
    """Mask password for console listing unless explicitly revealed."""
    if len(secret) <= 4:
        return "*" * len(secret)
    return secret[:2] + ("*" * (len(secret) - 4)) + secret[-2:]


class CommandIntent(Mapping[str, Any]):  # lightweight parsed structure via dataclass below
    pass


@dataclass(frozen=True)
class ParsedCmd:
    action: str
    args: Mapping[str, Any] = field(default_factory=dict)


_KEY_MAP = MappingProxyType({
    "enter": "Enter", "return": "Enter", "tab": "Tab",
    "escape": "Escape", "space": "Space", "down": "ArrowDown", "up": "ArrowUp",
})


def parse_command(text: str) -> Optional[ParsedCmd]:
    """Parse natural English / Hinglish commands into structured Brave actions."""
    t = re.sub(r"\s+", " ", text.strip())
    if not t:
        return None
    low = re.sub(r"^(?:please|can you|could you|hey|batu)\s+", "", t.lower()).strip(" .")

    rules: tuple[tuple[str, str], ...] = (
        (r"^(?:exit|quit|bye|close browser|band karo)$", "exit"),
        (r"^(?:help|commands|what can you do|madad)$", "help"),
        (r"^(?:tor|tor status|check tor)$", "tor_status"),
        (r"^(?:inspect|analyze|scan|status|what to do)$", "inspect"),
        (r"^(?:accounts|list accounts|saved accounts|vault|show all)$", "accounts"),
        (r"^(?:show|get|reveal|password for) (?:account |login |password )?(?:for |on )?(?P<site>.+)$", "show_account"),
        (r"^(?:delete|remove) (?:account )?(?:for )?(?P<site>.+)$", "delete_account"),
        (r"^save (?:account )?(?:for )?(?P<site>.+)$", "save_account"),
        (r"^(?:open (?P<site>.+?) and )?(?:make an account|create account|create an account|sign ?up|register)(?: on | for | at )?(?P<site2>.+)?$", "signup"),
        (r"^(?:open (?P<site>.+?) and )?(?:log ?in|sign ?in)(?: to | into | on | at )?(?P<site2>.+)?$", "login"),
        (r"^(?:new tab)(?: (?:with |to )?(?P<site>.+))?$", "new_tab"),
        (r"^close tab$", "close_tab"),
        (r"^(?:go )?back$", "back"),
        (r"^(?:refresh|reload)$", "reload"),
        (r"^(?:take a )?screenshot$", "screenshot"),
        (r"^read(?: page)?$", "read"),
        (r"^scroll (?P<dir>up|down|top|bottom)$", "scroll"),
        (r"^(?:click|open) (?P<ord>first|second|third|1st|2nd|3rd|\d+) (?:link|result)$", "click_nth"),
        (r"^click (?:on )?(?P<target>.+)$", "click"),
        (r"^type (?P<text>.+)$", "type"),
        (r"^press (?P<key>enter|return|tab|escape|space|up|down)$", "press"),
        (r"^(?:search(?: for)?|find|google) (?P<query>.+)$", "search"),
        (r"^(?:open|go to|visit|navigate to) (?P<site>.+)$", "open"),
    )
    for pat, act in rules:
        m = re.fullmatch(pat, low)
        if m:
            args = {k: v.strip() for k, v in m.groupdict().items() if v and v.strip()}
            if "site2" in args and "site" not in args:
                args["site"] = args.pop("site2")
            return ParsedCmd(act, args)
    return None


class BraveAccountAgent:
    """Interactive Brave Private-with-Tor assistant with AES-256-GCM vault & human-gate pauses."""

    def __init__(self, cfg: BraveConfig, service: BraveService, vault: VaultStore,
                 read_line: Callable[[str], str] = input) -> None:
        self._cfg = cfg
        self._svc = service
        self._vault = vault
        self._input = read_line
        self._running = True

    def execute_command(self, line: str) -> None:
        """Execute one natural user command cleanly inside Brave Private-with-Tor."""
        cmd = parse_command(line)
        if cmd is None:
            say('Not understood. Type "help" for examples (e.g. "make an account on github", "log in to reddit").')
            return
        act, args = cmd.action, dict(cmd.args)
        try:
            if act == "exit":
                self._running = False
                say("Closing Brave Private-with-Tor session cleanly...")
            elif act == "help":
                self._show_help()
            elif act == "tor_status":
                ok, detail = self._svc.submit(lambda b: b.tor_status())
                say(f"Tor connected={ok}: {detail}")
            elif act == "inspect":
                st = self._svc.submit(lambda b: b.inspect_page())
                self._report_page_guide(st)
            elif act == "accounts":
                self._cmd_accounts()
            elif act == "show_account":
                self._cmd_show_account(args["site"])
            elif act == "delete_account":
                ok = self._vault.delete(args["site"])
                say("Deleted saved account." if ok else "No matching account found.")
            elif act == "save_account":
                self._cmd_manual_save(args["site"])
            elif act == "open":
                _key, url = resolve_site_url(args["site"], self._cfg, self._vault)
                final = self._svc.submit(lambda b: b.goto(url))
                say(f"Opened in Brave Private-with-Tor: {final}")
            elif act == "search":
                url = self._cfg.default_search.format(query=quote_plus(args["query"]))
                final = self._svc.submit(lambda b: b.goto(url))
                say(f"Searching via Brave Tor: {final}")
            elif act == "signup":
                self._cmd_signup(args.get("site"))
            elif act == "login":
                self._cmd_login(args.get("site"))
            elif act == "click":
                lbl = self._svc.submit(lambda b: b.click_text(args["target"]))
                say(f"Clicked: {lbl}")
            elif act == "click_nth":
                om = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3}
                n = int(args["ord"]) if args["ord"].isdigit() else om.get(args["ord"], 1)
                say(f"Opened link: {self._svc.submit(lambda b: b.click_nth(n))}")
            elif act == "type":
                self._svc.submit(lambda b: b.type_text(args["text"]))
                say("Typed text.")
            elif act == "press":
                self._svc.submit(lambda b: b.press_key(_KEY_MAP[args["key"]]))
                say(f"Pressed {args['key']}.")
            elif act == "scroll":
                d = args["dir"]
                dy = {"down": 600, "up": -600, "top": -100000, "bottom": 100000}[d]
                self._svc.submit(lambda b: b.scroll_by(dy))
                say(f"Scrolled {d}.")
            elif act == "back":
                self._svc.submit(lambda b: b.back())
                say("Went back.")
            elif act == "reload":
                self._svc.submit(lambda b: b.reload())
                say("Reloaded.")
            elif act == "new_tab":
                url = resolve_site_url(args["site"], self._cfg, self._vault)[1] if "site" in args else None
                say(f"New tab: {self._svc.submit(lambda b: b.new_tab(url))}")
            elif act == "close_tab":
                self._svc.submit(lambda b: b.close_tab())
                say("Tab closed.")
            elif act == "screenshot":
                out = self._cfg.screenshots_dir / dt.datetime.now().strftime("brave_%Y%m%d_%H%M%S.png")
                saved = self._svc.submit(lambda b: b.screenshot(out))
                say(f"Saved screenshot: {saved}")
            elif act == "read":
                say(self._svc.submit(lambda b: b.read_text(700)))
        except BraveAgentError as exc:
            say_error(str(exc))

    def _show_help(self) -> None:
        print_system_guide("AVAILABLE COMMANDS (BRAVE PRIVATE WITH TOR)", [
            'Create account:  "make an account on <site>"  or  "sign up on proton.me"',
            'Log in again:    "log in to <site>"  (retrieves username/ID/password from encrypted vault)',
            'Vault accounts:  "accounts" | "show <site>" | "save <site>" | "delete <site>"',
            'Navigation:      "open <site>" | "search <query>" | "inspect" (what to do on current page)',
            'Page actions:    "click <text>" | "type <text>" | "scroll down/up" | "new tab" | "exit"',
        ])

    def _cmd_accounts(self) -> None:
        items = self._vault.list_all()
        if not items:
            say("No saved accounts yet in data/vault.enc.")
            return
        say("Saved accounts:")
        for e in items:
            say(f"  - {e.site_key:<22} id/user={e.username or e.email:<24} pass={mask_secret(e.password)}  ({e.url})")

    def _cmd_show_account(self, site: str) -> None:
        e = self._vault.find(site)
        if e is None:
            say(f"No saved account found for '{site}'.")
            return
        print_system_guide(f"SAVED CREDENTIALS FOR {e.site_key}", [
            f"URL:        {e.url}",
            f"Username:   {e.username or '(none)'}",
            f"Email / ID: {e.email or '(none)'}",
            f"Password:   {e.password}",
            f"To auto-fill login in Brave Tor, run:  log in to {e.site_key}",
        ])

    def _cmd_manual_save(self, site: str) -> None:
        key, url = resolve_site_url(site, self._cfg, self._vault)
        email = self._input("Email / Login ID: ").strip()
        user = self._input("Username (optional, Enter if same as email): ").strip() or email
        pwd = self._input("Password (Enter to generate strong random password): ").strip() or generate_strong_password()
        entry = self._vault.upsert(key, url, user, email, pwd)
        say(f"Saved encrypted credentials for {entry.site_key} (user={entry.username}).")

    def _report_page_guide(self, st: PageInspect) -> None:
        steps: list[str] = [f"Current page: {st.title or '(untitled)'} ({st.url})"]
        gate = st.gate_reason
        if gate:
            steps.append(f"HUMAN ACTION REQUIRED: {gate}")
            steps.append("Complete that check directly inside the Brave Private-with-Tor window (never bypassed automatically).")
        if st.has_password:
            steps.append("Login/Signup password field is visible -> run 'log in to <site>' or 'make an account on <site>'.")
        elif st.has_email or st.has_username:
            steps.append("Username/Email step visible -> fill & click Next/Continue.")
        else:
            steps.append("Look for Sign up / Log in links or use 'click <text>' / 'open <site>'.")
        print_system_guide("PAGE INSPECTION", steps)

    def _cmd_signup(self, site: Optional[str]) -> None:
        if site:
            site_key, url = resolve_site_url(site, self._cfg, self._vault)
            self._svc.submit(lambda b: b.goto(url))
        else:
            st_cur = self._svc.submit(lambda b: b.inspect_page())
            site_key = domain_key(st_cur.url) or "site"
            url = st_cur.url

        st = self._svc.submit(lambda b: b.inspect_page())
        if not st.has_password and not st.has_email:
            clicked = self._svc.submit(
                lambda b: b.try_click_nav(("Sign up", "Create account", "Register", "Join", "Get started")))
            if clicked:
                time.sleep(1.0)
                st = self._svc.submit(lambda b: b.inspect_page())

        if st.gate_reason:
            print_system_guide("SIGN-UP PAUSED AT SECURITY GATE", [
                f"Gate detected: {st.gate_reason}",
                "Complete any CAPTCHA / Tor verification directly in the open Brave Private-with-Tor window.",
                f"Then run 'make an account on {site_key}' again or 'save {site_key}' to record your credentials.",
            ])
            return

        email = self._input(f"Enter Email / ID for {site_key}: ").strip()
        default_user = generate_username(site_key.split(".")[0])
        user = self._input(f"Enter Username [Enter for '{default_user}']: ").strip() or default_user
        pwd_in = self._input("Enter Password [Enter for strong auto-generated password]: ").strip()
        password = pwd_in or generate_strong_password()

        filled = self._svc.submit(lambda b: b.fill_auth_fields(email, user, password, mode="signup"))
        self._vault.upsert(site_key, st.url or url, user, email, password, notes="created via brave_agent")

        guide = [
            f"Browser: Brave Private Window with Tor | Site: {site_key}",
            f"Filled visible fields: {', '.join(filled) if filled else 'none (review form in Brave)'}",
            f"Saved encrypted credentials -> Username/ID: {user} | Email: {email} | Password: {password}",
            "Review any extra fields (name/DOB/CAPTCHA/email verification) inside the Brave window.",
        ]
        confirm = self._input("Type 'submit' to press Sign Up in Brave (or press Enter to finish manually in Brave): ").strip().lower()
        if confirm in ("submit", "yes", "y"):
            st_now = self._svc.submit(lambda b: b.inspect_page())
            if st_now.gate_reason:
                guide.insert(0, f"STOPPED before submit: {st_now.gate_reason}")
            else:
                btn = self._svc.submit(lambda b: b.submit_form())
                guide.append(f"Clicked '{btn}'. Complete any email OTP/CAPTCHA if prompted by the site.")
        print_system_guide("ACCOUNT CREATED & SAVED TO ENCRYPTED VAULT", guide)

    def _cmd_login(self, site: Optional[str]) -> None:
        if site:
            site_key, url = resolve_site_url(site, self._cfg, self._vault)
        else:
            st_cur = self._svc.submit(lambda b: b.inspect_page())
            site_key = domain_key(st_cur.url)
            url = st_cur.url

        entry = self._vault.find(site_key)
        if entry is None:
            say(f"No saved account for '{site_key}'. Run 'make an account on {site_key}' or 'save {site_key}' first.")
            return

        target_url = entry.url or url
        if site and target_url:
            self._svc.submit(lambda b: b.goto(target_url))

        st = self._svc.submit(lambda b: b.inspect_page())
        if not st.has_password and not st.has_email and not st.has_username:
            clicked = self._svc.submit(lambda b: b.try_click_nav(("Log in", "Sign in", "Login")))
            if clicked:
                time.sleep(1.0)
                st = self._svc.submit(lambda b: b.inspect_page())

        if st.gate_reason:
            print_system_guide("LOGIN PAUSED AT SECURITY GATE", [
                f"Gate detected: {st.gate_reason}",
                f"Credentials for {entry.site_key}: Username/ID={entry.username or entry.email} | Password={entry.password}",
                "Complete the CAPTCHA / OTP / 2FA directly inside the open Brave Private-with-Tor window.",
            ])
            return

        filled = self._svc.submit(
            lambda b: b.fill_auth_fields(entry.email or entry.username, entry.username, entry.password, mode="login"))

        # Support 2-step login flows (email first -> Next -> password)
        if ("email" in filled or "username" in filled) and "password" not in filled:
            ans = self._input("2-step login detected (email filled, no password field yet). Type 'next' to click Next or Enter to handle manually: ").strip().lower()
            if ans in ("next", "y", "yes", "submit"):
                self._svc.submit(lambda b: b.submit_form())
                time.sleep(1.2)
                st2 = self._svc.submit(lambda b: b.inspect_page())
                if st2.gate_reason:
                    print_system_guide("COMPLETE VERIFICATION IN BRAVE", [
                        f"Gate detected: {st2.gate_reason}",
                        f"Password ready in vault for {entry.site_key}.",
                    ])
                    return
                if st2.has_password:
                    filled += self._svc.submit(
                        lambda b: b.fill_auth_fields(entry.email, entry.username, entry.password, mode="login"))

        say(f"Filled fields in Brave Tor ({entry.site_key}): {', '.join(filled) or 'none detected'}")
        submit_ans = self._input("Press 'y' + Enter to click Log In now (or Enter to review/click manually in Brave): ").strip().lower()
        if submit_ans in ("y", "yes", "submit"):
            btn = self._svc.submit(lambda b: b.submit_form())
            time.sleep(1.0)
            post = self._svc.submit(lambda b: b.inspect_page())
            if post.gate_reason:
                print_system_guide("VERIFICATION REQUIRED IN BRAVE", [
                    f"Submitted via '{btn}', and site now asks: {post.gate_reason}",
                    "Complete verification directly in the Brave Private-with-Tor window.",
                ])
            else:
                say(f"Login submitted via '{btn}'. Current URL: {post.url}")

    def run_interactive(self) -> None:
        """Main REPL command loop."""
        self._show_help()
        while self._running:
            try:
                line = self._input("brave-tor> ")
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip():
                self.execute_command(line)


# =============================================================================
# 5. DIAGNOSTICS, SELF-TEST & ENTRY POINT
# =============================================================================
def run_doctor(cfg: BraveConfig) -> int:
    """Check Brave executable, Tor component, Playwright, cryptography, and vault."""
    say(f"Brave Tor Agent Doctor (Python {sys.version.split()[0]}, {platform.system()})")
    failures = 0

    def row(status: str, label: str, detail: str) -> None:
        say(f"  [{status:<4}] {label:<18} {detail}")

    brave = find_brave_executable()
    row("OK" if brave else "MISS", "Brave Browser", str(brave or "Install from https://brave.com/download/"))
    if brave is None:
        failures += 1

    for mod, pkg in (("playwright.sync_api", "playwright"), ("cryptography", "cryptography")):
        ok = importlib.util.find_spec(mod.split(".")[0]) is not None
        row("OK" if ok else "MISS", pkg, "installed" if ok else f"run: pip install {pkg}")
        if not ok:
            failures += 1

    local_comp = Path.home() / r"AppData\Local\BraveSoftware\Brave-Browser\User Data\cpoalefficncklhjfpglfiplenlpccdb"
    row("OK" if (local_comp.exists() or (cfg.profile_dir / "tor").exists()) else "WARN",
        "Brave Tor", "component present" if local_comp.exists() else "downloads automatically on first --tor launch")
    row("OK" if cfg.vault_path.exists() else "WARN", "Vault", str(cfg.vault_path))
    return EXIT_RUNTIME if failures else EXIT_OK


def run_selftest(cfg: BraveConfig) -> int:
    """Offline self-test for AES-GCM vault, command parsing, Tor status parser, and Playwright form inspector."""
    import http.server
    import tempfile

    passed = 0
    failed = 0

    def check(ok: bool, tag: str, msg: str) -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
        else:
            failed += 1
        say(f"{'PASS' if ok else 'FAIL'}  {tag:<10} {msg}")

    # 1. Vault encryption round-trip, wrong passphrase, and delete
    with tempfile.TemporaryDirectory() as td:
        vpath = Path(td) / "vault.enc"
        v1 = VaultStore(vpath, "master-pass-123")
        pwd = generate_strong_password(18)
        check(len(pwd) == 18 and any(c.isupper() for c in pwd) and any(c.isdigit() for c in pwd),
              "vault_pwd", "strong random password generated")
        v1.upsert("github.com", "https://github.com/login", "dev_user", "dev@example.com", pwd)
        v2 = VaultStore(vpath, "master-pass-123")
        got = v2.find("github")
        check(got is not None and got.password == pwd and got.username == "dev_user",
              "vault_enc", "AES-256-GCM decrypt matches exact credentials")
        try:
            VaultStore(vpath, "wrong-password")
            check(False, "vault_auth", "rejects wrong passphrase")
        except VaultError:
            check(True, "vault_auth", "rejects wrong passphrase")
        check(v2.delete("github"), "vault_del", "deletes credential entry")

    # 2. Natural command parsing + Tor status text parsing
    cmd_cases = [
        ("make an account on github", "signup", {"site": "github"}),
        ("open reddit.com and log in", "login", {"site": "reddit.com"}),
        ("sign up on proton.me", "signup", {"site": "proton.me"}),
        ("show password for github", "show_account", {"site": "github"}),
        ("open wikipedia", "open", {"site": "wikipedia"}),
        ("tor status", "tor_status", {}),
        ("inspect", "inspect", {}),
    ]
    for raw, exp_act, exp_args in cmd_cases:
        parsed = parse_command(raw)
        check(parsed is not None and parsed.action == exp_act
              and all(parsed.args.get(k) == v for k, v in exp_args.items()),
              "cmd", f"{raw!r} -> {parsed}")

    check(parse_tor_status_text("Tor is connecting… 30% Loading networkstatus consensus")[0] == "connecting",
          "tor_parse", "detects connecting progress")
    check(parse_tor_status_text("Connected Private Window with Tor")[0] == "connected",
          "tor_parse", "detects Tor connected state")

    # 3. Headless Playwright form fill + CAPTCHA gate detection against local HTML server
    HTML_SIGNUP = """<html><body><form>
      <input type="email" name="email">
      <input type="text" name="username">
      <input type="password" name="pw1">
      <input type="password" name="pw2">
      <button type="submit">Create account</button>
    </form></body></html>"""
    HTML_GATE = """<html><body><div class="g-recaptcha"></div><p>Verify you are human</p><input type="password"></body></html>"""

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write((HTML_GATE if self.path == "/gate" else HTML_SIGNUP).encode())
        def log_message(self, *a):
            pass

    if importlib.util.find_spec("playwright") is None:
        say("SKIP  browser_e2e playwright not installed (running headless unit checks)")
    else:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log = logging.getLogger("brave_agent.selftest")
        with tempfile.TemporaryDirectory() as pd:
            tcfg = BraveConfig(profile_dir=Path(pd) / "prof", screenshots_dir=Path(pd) / "shots", vault_path=Path(pd) / "v.enc")
            svc = BraveService(tcfg, log, headless_test=True)
            try:
                svc.start()
                svc.submit(lambda b: b.goto(f"http://127.0.0.1:{port}/signup"))
                st1 = svc.submit(lambda b: b.inspect_page())
                check(st1.has_email and st1.has_username and st1.password_count == 2 and st1.gate_reason is None,
                      "form_ins", "detects signup email+username+2 passwords cleanly")
                filled = svc.submit(lambda b: b.fill_auth_fields("a@b.com", "user_1", "Str0ng!Pass#99", mode="signup"))
                check(set(filled) >= {"email", "username", "password", "confirm_password"},
                      "form_fill", f"filled fields={filled}")
                svc.submit(lambda b: b.goto(f"http://127.0.0.1:{port}/gate"))
                st2 = svc.submit(lambda b: b.inspect_page())
                check(st2.captcha_detected and st2.gate_reason is not None,
                      "gate_det", "flags CAPTCHA/human gate cleanly without bypassing")
            finally:
                svc.stop()
                srv.shutdown()

    say(f"\n{passed}/{passed + failed} checks passed.")
    return EXIT_RUNTIME if failed else EXIT_OK


def _setup_logging(cfg: BraveConfig) -> logging.Logger:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("brave_agent")
    log.setLevel(logging.INFO)
    if not log.handlers:
        fh = logging.handlers.RotatingFileHandler(
            cfg.log_dir / "brave_agent.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"))
        log.addHandler(fh)
    return log


def _prompt_passphrase() -> str:
    env_pw = os.environ.get("BATU_VAULT_KEY", "")
    if env_pw:
        return env_pw
    prompt = "Enter vault master passphrase (creates data/vault.enc if new): "
    try:
        if sys.stdin.isatty():
            pw = getpass.getpass(prompt)
            if pw:
                return pw
    except Exception:
        pass
    return input(prompt)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Run without arguments to launch Brave Private-with-Tor + guided vault agent."""
    p = argparse.ArgumentParser(prog="brave_agent.py", description="Brave Private-with-Tor Login & Account Assistant.")
    p.add_argument("--doctor", action="store_true", help="check Brave browser, Tor component, and dependencies")
    p.add_argument("--selftest", action="store_true", help="run self-tests and exit")
    p.add_argument("--private", action="store_true", help="use regular Brave Private window instead of Private-with-Tor")
    p.add_argument("--passphrase", default="", help="vault passphrase (avoid shell history; prefer interactive prompt)")
    p.add_argument("--tor-timeout", type=float, default=45.0, help="seconds to wait for Brave Tor bootstrap")
    args = p.parse_args(argv)

    cfg = BraveConfig(use_tor=not bool(args.private), tor_wait_s=max(5.0, float(args.tor_timeout)))
    for d in (DATA_DIR, cfg.profile_dir, cfg.screenshots_dir, cfg.log_dir):
        d.mkdir(parents=True, exist_ok=True)
    logger = _setup_logging(cfg)

    if args.doctor:
        return run_doctor(cfg)
    if args.selftest:
        return run_selftest(cfg)

    passphrase = args.passphrase or _prompt_passphrase()
    try:
        vault = VaultStore(cfg.vault_path, passphrase)
    except BraveAgentError as exc:
        say_error(str(exc))
        return EXIT_STARTUP

    svc = BraveService(cfg, logger)

    def _sig_handler(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _sig_handler)
    except (ValueError, OSError, AttributeError):
        pass

    try:
        say(f"Starting Brave ({'Private Window with Tor' if cfg.use_tor else 'Private Window'})...")
        svc.start()
        agent = BraveAccountAgent(cfg, svc, vault)
        agent.run_interactive()
        return EXIT_OK
    except KeyboardInterrupt:
        say("\nShutting down...")
        return EXIT_OK
    except BraveAgentError as exc:
        say_error(str(exc))
        return EXIT_RUNTIME
    finally:
        svc.stop()


if __name__ == "__main__":
    raise SystemExit(main())

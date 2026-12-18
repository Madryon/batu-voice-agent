"""Freefall-adapted multi-tier SafetyGate & double-Escape KillSwitch (MIT adapted).

Checks before executing shell, UI clicks, hotkeys, or dictation:
1. Hard deny: remote-fetch-to-shell (`curl x | bash`, `iwr | iex`), encoded PowerShell,
   recursive root format/wipe commands.
2. Always confirm: password fields, irreversible verbs in English/Hindi/Hinglish
   (buy, pay, send, delete, password, login), close/quit combos (`alt+f4`, `ctrl+w`).
3. Fast safe path: harmless navigation/search fields without risky words or digits.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .redact import security_readings

_PIPE_TO_SHELL_RE = re.compile(
    r"(?is)\b(?:curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)\b[^\r\n]*?"
    r"(?:\|\s*(?:[a-z0-9_./\\-]*/)?(?:ba|z|da|k|a|c|tc|mk|ya)?sh\b"
    r"|\|\s*(?:python[0-9.]*|perl|ruby|node|php|pwsh|powershell(?:\.exe)?|cmd(?:\.exe)?|iex|invoke-expression)\b"
    r"|>\s*>\()"
)
_SUBSHELL_FETCH_RE = re.compile(
    r"(?is)(?:(?:ba|z|da|k|a|c)?sh\b|\beval\b|\bsource\b|\biex\b|\binvoke-expression\b)"
    r"[^\r\n]{0,80}(?:\$\(|`|<|\biwr\b|\birm\b)[^\r\n]*?\b(?:curl|wget|iwr|irm)\b"
)
_ENCODED_PS_RE = re.compile(
    r"(?is)\b(?:powershell|pwsh)(?:\.exe)?\b[^\r\n]*\s-(?:e|ec|enc|encodedcommand)\b"
)
_DANGEROUS_WIPE_RE = re.compile(
    r"(?is)(?:\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/|~|\$home|\*)(?=$|\s|[;&|])"
    r"|\bmkfs(?:\.\w+)?\s+/dev/"
    r"|\bformat\s+[a-z]:(?=$|\s|[;&|])"
    r"|\bdel\s+/(?:f|s|q)[^\r\n]*?(?:[a-z]:\\|\*)"
    r"|\bdd\s+if=[^\r\n]+\bof=/dev/)"
)

RISKY_EN_RE = re.compile(
    r"\b(send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|"
    r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|"
    r"eras(?:e|es|ing|ure)|trash(?:es|ing)?|empty(?:ing)?\s+(?:the\s+)?trash|permanently|"
    r"uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table|buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|"
    r"payments?|checkout|plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|"
    r"transfer(?:s|ring)?|wires?|passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|"
    r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|resend(?:s|ing)?|"
    r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order)|"
    r"kharid(?:o|na)?|bhugtan|bhej(?:o|na)?|hata(?:o|na)?|mita(?:o|na)?)\b",
    re.I,
)
RISKY_HI_PLAIN_RE = re.compile(
    r"भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|"
    r"लॉग\s*इन|लॉगिन|साइन\s*इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें"
)
BACKS_OUT_RE = re.compile(
    r"^(?:cancel|no|not now|don'?t.*|keep.*|close|back|dismiss|never mind|"
    r"रद्द करें|रद्द|बंद करें|नहीं|mat karo|rehne do)$",
    re.I,
)
SAFE_SEARCH_ROLE_RE = re.compile(r"(?:search|textbox|edit|textfield|axtextfield|axsearchfield)", re.I)
RISKY_CLOSE_COMBOS = frozenset({
    "alt+f4", "ctrl+w", "ctrl+q", "ctrl+shift+w", "cmd+w", "cmd+q", "shift+delete",
})


class KillSwitch:
    """Emergency stop: pressing Esc twice inside `window_s` halts execution immediately."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.window_s = max(0.2, float(window_s))
        self._last_esc: Optional[float] = None
        self._stopped = threading.Event()
        self.reason: Optional[str] = None
        self._lock = threading.RLock()

    def on_escape(self, now: Optional[float] = None) -> bool:
        """Record an Esc keypress at monotonic `now`. Returns True if double-Esc triggered stop."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._last_esc is not None and 0.0 <= (t - self._last_esc) <= self.window_s:
                self._last_esc = None
                self.trigger("Esc pressed twice")
                return True
            self._last_esc = t
            return False

    def trigger(self, reason: str) -> None:
        with self._lock:
            if not self._stopped.is_set():
                self.reason = reason
                self._stopped.set()

    def reset(self) -> None:
        with self._lock:
            self.reason = None
            self._last_esc = None
            self._stopped.clear()

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()


@dataclass(frozen=True)
class SafetyVerdict:
    decision: str  # allow | confirm | deny
    reason: str = ""
    matched: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    @property
    def denied(self) -> bool:
        return self.decision == "deny"

    @property
    def needs_confirm(self) -> bool:
        return self.decision == "confirm"


class SafetyGate:
    """Enforces Freefall-style hard deny rules and irreversible-action confirmations."""

    def check_shell_command(self, cmd: str) -> SafetyVerdict:
        """Check raw CLI text for remote script pipes, encoded shells, or destructive wipes."""
        raw = str(cmd or "").strip()
        if not raw:
            return SafetyVerdict("deny", "Empty command is not allowed.")
        normalized_lines = raw.replace("\\\n", " ").replace("`\n", " ")
        for view in (normalized_lines, *security_readings(normalized_lines)):
            if _PIPE_TO_SHELL_RE.search(view) or _SUBSHELL_FETCH_RE.search(view):
                return SafetyVerdict("deny", "Blocked piped remote script execution.", matched="pipe-to-shell")
            if _ENCODED_PS_RE.search(view):
                return SafetyVerdict("deny", "Blocked encoded PowerShell execution.", matched="encoded-powershell")
            if _DANGEROUS_WIPE_RE.search(view):
                return SafetyVerdict("deny", "Blocked destructive filesystem wipe command.", matched="destructive-wipe")
        return SafetyVerdict("allow")

    def check_target_action(
        self,
        action: str,
        *,
        target_name: str = "",
        text: str = "",
        is_password: bool = False,
        hotkey: str = "",
        in_dialog: bool = False,
    ) -> SafetyVerdict:
        """Evaluate whether a UI/hotkey/type action may run immediately, needs confirmation, or is denied."""
        if text:
            shell_chk = self.check_shell_command(text)
            if shell_chk.denied:
                return shell_chk

        if is_password:
            return SafetyVerdict("confirm", "Target is a password/credential field.", matched="password-field")

        combo = "+".join(p.strip().lower() for p in hotkey.split("+") if p.strip())
        if combo in RISKY_CLOSE_COMBOS:
            return SafetyVerdict("confirm", f"Confirm window/delete shortcut '{combo}'?", matched=combo)

        name_clean = target_name.strip()
        for view in security_readings(name_clean):
            if BACKS_OUT_RE.match(view):
                return SafetyVerdict("allow", "Safe dialog back-out action.")
            m = RISKY_EN_RE.search(view) or RISKY_HI_PLAIN_RE.search(view)
            if m:
                return SafetyVerdict(
                    "confirm",
                    f"Action '{action}' on '{name_clean or text}' looks irreversible ('{m.group(0)}'). Confirm?",
                    matched=m.group(0),
                )

        if in_dialog and text:
            return SafetyVerdict("confirm", "Submitting text inside a dialog requires confirmation.", matched="dialog")
        return SafetyVerdict("allow")

    def fast_field_ok(self, role: str, label: str, *, is_password: bool = False) -> bool:
        """True only for plain search/text inputs whose label has no credential/payment/risk terms."""
        if is_password or not role or not SAFE_SEARCH_ROLE_RE.search(role):
            return False
        clean = label.strip()
        if not clean:
            return False
        for view in security_readings(clean):
            if RISKY_EN_RE.search(view) or RISKY_HI_PLAIN_RE.search(view):
                return False
        return True

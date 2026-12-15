"""Deterministic regex + rapidfuzz command router with multi-step 'and then' chaining."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from rapidfuzz import fuzz, process


@dataclass(frozen=True)
class ParsedStep:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(frozen=True)
class RouteResult:
    kind: str  # steps | confirm | cancel | mode | whisper | unknown
    steps: tuple[ParsedStep, ...] = ()
    reply: str = ""
    mode_delta: Optional[str] = None
    whisper_delta: Optional[bool] = None
    raw: str = ""


_CHAIN_SPLIT_RE = re.compile(r"\s+\band\s+then\b\s+", re.IGNORECASE)

_PARAM_PATTERNS: tuple[tuple[re.Pattern[str], str, dict[str, Any]], ...] = (
    # Learning loop
    (re.compile(r"^replace\s+['\"]?(?P<wrong>.+?)['\"]?\s+with\s+['\"]?(?P<right>.+?)['\"]?$", re.I),
     "learn_correction", {}),
    # Power controls (destructive shutdown checked BEFORE close <app>!)
    (re.compile(r"^(?:shut\s*down(?:\s+(?:the\s+)?pc|\s+computer)?|close\s+pc)$", re.I),
     "system_power", {"action": "shutdown"}),
    (re.compile(r"^cancel\s+shut\s*down$", re.I),
     "cancel_shutdown", {}),
    (re.compile(r"^restart(?:\s+(?:the\s+)?pc|\s+computer)?$", re.I),
     "system_power", {"action": "restart"}),
    (re.compile(r"^sleep\s+(?:the\s+)?(?:pc|computer)$", re.I),
     "system_power", {"action": "sleep"}),
    (re.compile(r"^lock(?:\s+(?:the\s+)?screen|\s+pc)?$", re.I),
     "system_power", {"action": "lock"}),
    # One-shot typing & raw CLI (preserve inner text case cleanly)
    (re.compile(r"^type\s+(?P<text>.+)$", re.I), "type_text", {}),
    (re.compile(r"^run\s+command\s+(?P<cmd>.+)$", re.I), "raw_cli", {}),
    (re.compile(r"^run\s+python\s+(?P<target>.+)$", re.I), "dev_cli", {"action": "run_python"}),
    # Stateful filesystem commands (must precede generic open <app>)
    (re.compile(r"^(?:go\s+to|open)\s+(?P<target>downloads|desktop|documents|docs|projects|home)$", re.I),
     "fs_goto", {}),
    (re.compile(r"^open\s+folder\s+(?P<name>.+)$", re.I), "fs_open_folder", {}),
    (re.compile(r"^create\s+folder\s+(?P<name>.+)$", re.I), "fs_mkdir", {}),
    (re.compile(r"^open\s+(?P<target>.+?)\s+in\s+(?:vs\s*code|vscode|code)$", re.I), "fs_open_vscode", {}),
    (re.compile(r"^find\s+file\s+(?P<query>.+)$", re.I), "fs_find", {}),
    # Direct web URL searches (must precede open <app>)
    (re.compile(r"^open\s+youtube\s+and\s+search\s+(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {"engine": "youtube"}),
    (re.compile(r"^search\s+(?P<engine>youtube|github|google)\s+(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {}),
    (re.compile(r"^search\s+(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {"engine": "google"}),
    # Tabs / close app
    (re.compile(r"^close\s+(?:this\s+|the\s+|current\s+)?tab$", re.I),
     "hotkey_action", {"action": "close_tab"}),
    (re.compile(r"^close\s+(?:(?:this|the|current|active)\s+)?(?:app|application|window)$", re.I),
     "close_app", {"name": ""}),
    (re.compile(r"^close\s+(?P<name>.+)$", re.I), "close_app", {}),
    (re.compile(r"^(?:open|launch|start)\s+(?P<name>.+)$", re.I), "open_app", {}),
)

_EXACT_COMMANDS: dict[str, tuple[str, dict[str, Any]]] = {
    "backspace": ("dictation_edit", {"action": "backspace"}),
    "delete last word": ("dictation_edit", {"action": "delete_word"}),
    "undo": ("dictation_edit", {"action": "undo"}),
    "select all": ("dictation_edit", {"action": "select_all"}),
    "new line": ("dictation_edit", {"action": "new_line"}),
    "press enter": ("dictation_edit", {"action": "new_line"}),
    "copy": ("dictation_edit", {"action": "copy"}),
    "paste": ("dictation_edit", {"action": "paste"}),
    "open keyboard": ("dictation_edit", {"action": "open_keyboard"}),
    "next tab": ("hotkey_action", {"action": "next_tab"}),
    "previous tab": ("hotkey_action", {"action": "prev_tab"}),
    "switch window": ("hotkey_action", {"action": "switch_window"}),
    "minimize window": ("hotkey_action", {"action": "minimize_window"}),
    "scroll up": ("hotkey_action", {"action": "scroll_up"}),
    "scroll down": ("hotkey_action", {"action": "scroll_down"}),
    "volume up": ("hotkey_action", {"action": "volume_up"}),
    "volume down": ("hotkey_action", {"action": "volume_down"}),
    "mute": ("hotkey_action", {"action": "volume_mute"}),
    "go back": ("fs_back", {}),
    "show current folder": ("fs_show_current", {}),
    "git status": ("dev_cli", {"action": "git_status"}),
    "git pull": ("dev_cli", {"action": "git_pull"}),
    "open terminal here": ("dev_cli", {"action": "open_terminal"}),
    "list files": ("dev_cli", {"action": "list_files"}),
}

_CONFIRM_SET = frozenset(("confirm", "yes confirm", "confirm please"))
_CANCEL_SET = frozenset(("cancel", "never mind", "abort", "no cancel"))
_DICTATION_ON = frozenset(("start typing", "dictation mode", "dictation on"))
_DICTATION_OFF = frozenset(("stop typing", "command mode", "dictation off"))
_SLEEP_SET = frozenset(("go to sleep", "sleep mode"))
_WHISPER_ON = frozenset(("whisper mode", "whisper mode on", "enable whisper mode"))
_WHISPER_OFF = frozenset(("normal mode", "whisper mode off", "disable whisper mode"))
_EXIT_SET = frozenset(("exit batu", "quit batu", "close batu", "stop listening", "bye batu", "goodbye batu"))
_HELP_SET = frozenset(("help", "what can you do", "list commands", "show commands"))
_WAKE_SET = frozenset(("hello batu", "hey batu", "hi batu", "hey jarvis", "wake up"))


def _clean_utterance(text: str) -> str:
    cleaned = re.sub(r"^(?:hey\s+jarvis|hey\s+batu|batu|please)\s*[, ]+", "", text.strip(), flags=re.I)
    return cleaned.strip(" .!?,")


class CommandRouter:
    """Fast deterministic + rapidfuzz router supporting chained steps."""

    def __init__(self, fuzzy_threshold: float = 82.0) -> None:
        self._fuzzy_threshold = float(fuzzy_threshold)
        self._exact_keys: list[str] = list(_EXACT_COMMANDS.keys())

    def parse_single(self, raw_clause: str) -> Optional[ParsedStep]:
        """Parse one clause into a ParsedStep via regex first, then rapidfuzz ratio."""
        raw = raw_clause.strip()
        cleaned = _clean_utterance(raw)
        if not cleaned:
            return None
        low = re.sub(r"\s+", " ", cleaned.lower())

        hit = _EXACT_COMMANDS.get(low)
        if hit is not None:
            return ParsedStep(tool=hit[0], args=dict(hit[1]), raw=raw)

        for pat, tool, base_args in _PARAM_PATTERNS:
            m = pat.match(cleaned)
            if m:
                merged = dict(base_args)
                for k, v in m.groupdict().items():
                    if v is not None:
                        merged[k] = v.strip()
                return ParsedStep(tool=tool, args=merged, raw=raw)

        best = process.extractOne(low, self._exact_keys, scorer=fuzz.ratio, score_cutoff=self._fuzzy_threshold)
        if best is not None:
            tool, args = _EXACT_COMMANDS[best[0]]
            return ParsedStep(tool=tool, args=dict(args), raw=raw)
        return None

    def route(self, text: str) -> RouteResult:
        """Route one utterance (control flags, single step, or 'and then' chain)."""
        raw = text.strip()
        cleaned = _clean_utterance(raw)
        low = re.sub(r"\s+", " ", cleaned.lower())
        if not low:
            return RouteResult(kind="unknown", raw=raw)

        if low in _CONFIRM_SET:
            return RouteResult(kind="confirm", raw=raw)
        if low in _CANCEL_SET:
            return RouteResult(kind="cancel", raw=raw)
        if low in _WHISPER_ON:
            return RouteResult(kind="whisper", whisper_delta=True, reply="Whisper Mode ON.", raw=raw)
        if low in _WHISPER_OFF:
            return RouteResult(kind="whisper", whisper_delta=False, reply="Normal Mode ON.", raw=raw)
        if low in _DICTATION_ON:
            return RouteResult(kind="mode", mode_delta="DICTATION", reply="Dictation mode active.", raw=raw)
        if low in _DICTATION_OFF:
            return RouteResult(kind="mode", mode_delta="COMMAND", reply="Command mode active.", raw=raw)
        if low in _SLEEP_SET:
            return RouteResult(kind="mode", mode_delta="SLEEP", reply="Sleeping.", raw=raw)
        if low in _WAKE_SET:
            return RouteResult(kind="mode", mode_delta="COMMAND", reply="Listening in COMMAND mode.", raw=raw)
        if low in _EXIT_SET:
            return RouteResult(kind="exit", reply="Closing Batu.", raw=raw)
        if low in _HELP_SET:
            return RouteResult(
                kind="help",
                reply=(
                    "Commands: open <app> | close <app> | search <q> | open youtube and search <q> | "
                    "open desktop/downloads | list files | find file <q> | start typing / stop typing | "
                    "whisper mode | git status | shut down pc (say confirm) | exit batu"
                ),
                raw=raw,
            )

        # Preserve full phrase for one-shot typing / raw CLI / learning replacement
        single_override = None
        for head in ("type ", "run command ", "replace "):
            if low.startswith(head):
                single_override = self.parse_single(cleaned)
                break
        if single_override is not None:
            return RouteResult(kind="steps", steps=(single_override,), raw=raw)

        clauses: Sequence[str] = _CHAIN_SPLIT_RE.split(cleaned)
        parsed: list[ParsedStep] = []
        for clause in clauses:
            step = self.parse_single(clause)
            if step is None:
                return RouteResult(kind="unknown", reply=f"Not understood: {raw}", raw=raw)
            parsed.append(step)
        return RouteResult(kind="steps", steps=tuple(parsed), raw=raw)

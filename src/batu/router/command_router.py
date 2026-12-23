"""Deterministic regex + rapidfuzz command router with multi-step 'and then' chaining."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from rapidfuzz import fuzz, process

from ..stt.fumble_recovery import apply_voice_phonetics, normalize_word_count


@dataclass(frozen=True)
class ParsedStep:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(frozen=True)
class RouteResult:
    kind: str  # steps | confirm | cancel | mode | whisper | unknown | help | exit
    steps: tuple[ParsedStep, ...] = ()
    reply: str = ""
    mode_delta: Optional[str] = None
    whisper_delta: Optional[bool] = None
    raw: str = ""


_CHAIN_SPLIT_RE = re.compile(r"\s+\band\s+then\b\s+", re.IGNORECASE)
_SOFT_CHAIN_SPLIT_RE = re.compile(
    r"\s*,\s*|\s+\band\s+(?=(?:open|launch|start|close|exit|quit|search|google|go\s+to|type|turn\s+off|shut\s*down|restart)\b)",
    re.IGNORECASE,
)
_APP_MULTI_CLAUSE_RE = re.compile(
    r",|\band\s+(?:open|launch|start|close|exit|quit|go\s+to|type|turn\s+off|shut\s*down|restart)\b",
    re.IGNORECASE,
)

_PARAM_PATTERNS: tuple[tuple[re.Pattern[str], str, dict[str, Any]], ...] = (
    # Learning loop
    (re.compile(r"^replace\s+['\"]?(?P<wrong>.+?)['\"]?\s+with\s+['\"]?(?P<right>.+?)['\"]?$", re.I),
     "learn_correction", {}),
    # Saved Skydive/Freefall voice routines
    (re.compile(r"^(?:save|create|add)\s+routine\s+(?P<name>.+?)\s+(?:as|to|means)\s+(?P<commands>.+)$", re.I),
     "routine_save", {}),
    (re.compile(r"^(?:run|start|replay|execute)\s+routine\s+(?P<name>.+)$|^routine\s+(?P<hi_name>.+?)\s+chalao$", re.I),
     "routine_run", {}),
    (re.compile(r"^delete\s+routine\s+(?P<name>.+)$", re.I),
     "routine_delete", {}),
    # Power controls (destructive shutdown checked BEFORE close <app>!)
    (re.compile(
        r"^(?:shut\s*down|shutdown|turn\s+off|power\s+off|close)(?:\s+(?:the|my))?\s+(?:pc|computer|laptop|system)$"
        r"|^(?:shut\s*down|shutdown)$",
        re.I,
    ), "system_power", {"action": "shutdown"}),
    (re.compile(r"^cancel\s+shut\s*down$", re.I),
     "cancel_shutdown", {}),
    (re.compile(r"^(?:restart|reboot)(?:\s+(?:the|my)?\s*(?:pc|computer|laptop|system))?$", re.I),
     "system_power", {"action": "restart"}),
    (re.compile(r"^sleep\s+(?:the\s+)?(?:pc|computer)$", re.I),
     "system_power", {"action": "sleep"}),
    (re.compile(r"^lock(?:\s+(?:the\s+)?screen|\s+pc)?$", re.I),
     "system_power", {"action": "lock"}),
    # Dictation & inline keyboard edits (word/multi-count MUST precede generic commands)
    (re.compile(
        r"^(?:backspace|back\s*space|delete|erase|remove)\s+(?:last\s+|the\s+)?"
        r"(?P<count>\d+|one|two|to|too|three|four|five|six|seven|eight|nine|ten)\s+words?(?:\s+please)?$",
        re.I,
    ), "dictation_edit", {"action": "delete_word"}),
    (re.compile(
        r"^(?:backspace|back\s*space|delete|erase|remove)(?:\s+(?:the|last|a|one|complete|full|whole|entire))?\s+word$",
        re.I,
    ), "dictation_edit", {"action": "delete_word"}),
    (re.compile(r"^(?:delete|erase|clear)\s+next\s+word$", re.I),
     "dictation_edit", {"action": "delete_next_word"}),
    (re.compile(
        r"^(?:backspace|back\s*space)\s+(?P<count>\d+|one|two|to|too|three|four|five|six|seven|eight|nine|ten)"
        r"(?:\s+(?:times?|letters?|characters?))?$",
        re.I,
    ), "dictation_edit", {"action": "backspace"}),
    (re.compile(
        r"^(?:press\s+|hit\s+)?delete(?:\s+(?:button|key))?\s+"
        r"(?P<count>\d+|one|two|to|too|three|four|five|six|seven|eight|nine|ten)(?:\s+times?)?$",
        re.I,
    ), "dictation_edit", {"action": "delete"}),
    (re.compile(r"^(?:delete|clear|remove|erase)\s+(?:this\s+|the\s+|current\s+)?line$", re.I),
     "dictation_edit", {"action": "delete_line"}),
    (re.compile(r"^(?:delete|clear|remove|erase)\s+all(?:\s+(?:the\s+)?(?:text|words|everything))?$", re.I),
     "dictation_edit", {"action": "delete_all"}),
    # Skydive UI element targeting, number click, dry-run preview & pointing
    (re.compile(r"^(?:dry\s+run|preview)\s+click(?:\s+on)?\s+(?P<target>.+)$", re.I),
     "screen_click_target", {"dry_run": True}),
    (re.compile(r"^(?:click|tap|press)\s+(?:number\s+|num\s+|#)?(?P<target>\d+)$", re.I),
     "screen_click_target", {}),
    (re.compile(r"^(?:point\s+to|highlight|show\s+where(?:\s+is)?)\s+(?P<target>.+?)(?:\s+button)?$", re.I),
     "screen_annotate", {}),
    (re.compile(
        r"^(?:click(?:\s+on)?(?:\s+the)?|tap(?:\s+on)?)\s+(?P<target>.+?)(?:\s+button|\s+link)?$"
        r"|^(?P<hi_target>.+?)\s+(?:pe|par)\s+click\s+karo$",
        re.I,
    ), "screen_click_target", {}),
    # Notes, peers, and app close variants
    (re.compile(r"^(?:take|add|save|write)\s+(?:a\s+)?note(?:\s+that)?\s+(?P<text>.+)$", re.I),
     "take_note", {}),
    (re.compile(r"^(?:on\s+pc|tell\s+pc|send\s+to\s+pc|peer)\s+(?P<peer>[a-z0-9_-]+)\s+(?:to\s+)?(?P<cmd>.+)$", re.I),
     "send_peer", {}),
    # One-shot typing & raw CLI (preserve inner text case cleanly)
    (re.compile(r"^type\s+(?:this(?:\s+and\s+then)?|on\s+(?:the\s+)?screen)[:,\s]+(?P<text>.+)$", re.I),
     "type_text", {}),
    (re.compile(r"^type(?:[,:]+\s*|\s+)(?P<text>.+)$", re.I), "type_text", {}),
    (re.compile(r"^run\s+command\s+(?P<cmd>.+)$", re.I), "raw_cli", {}),
    (re.compile(r"^run\s+python\s+(?P<target>.+)$", re.I), "dev_cli", {"action": "run_python"}),
    # Stateful filesystem commands (must precede generic open <app>)
    (re.compile(r"^(?:go\s+to|open)\s+(?P<target>downloads|desktop|documents|docs|projects|home)$", re.I),
     "fs_goto", {}),
    (re.compile(r"^open\s+(?:folder|directory)\s+(?P<name>.+)$", re.I), "fs_open_folder", {}),
    (re.compile(r"^(?:show\s+(?:current\s+)?(?:folder|directory)|open\s+(?:(?:this|current|the|any)\s+)?(?:folder|directory)(?:\s+in\s+(?:my\s+)?system)?|open\s+file\s+explorer)$", re.I),
     "fs_show_current", {}),
    (re.compile(r"^create\s+folder\s+(?P<name>.+)$", re.I), "fs_mkdir", {}),
    (re.compile(r"^open\s+(?P<target>.+?)\s+in\s+(?:vs\s*code|vscode|code)$", re.I), "fs_open_vscode", {}),
    (re.compile(r"^find\s+file\s+(?P<query>.+)$", re.I), "fs_find", {}),
    # Browser + site / web searches (must precede generic open <app> and generic search <query>)
    (re.compile(
        r"^(?:open|go\s+to|launch|visit)\s+(?P<browser>browser|brave|chrome|edge)\s+(?:and\s+)?"
        r"(?:open|go\s+to|visit|search(?:\s+for)?)\s+"
        r"(?P<name>youtube|you\s+tube|google|github|gmail|chatgpt|gemini|reddit|wikipedia)$",
        re.I,
    ), "open_app", {}),
    (re.compile(
        r"^(?:open|go\s+to|launch)\s+(?P<browser>browser|brave|chrome|edge)\s+(?:and\s+)?search\s+"
        r"(?:(?P<engine>youtube|github|google|duckduckgo|bing)\s+(?:for\s+)?)?(?P<query>.+)$",
        re.I,
    ), "web_search", {"engine": "google"}),
    (re.compile(r"^(?:open|go\s+to|launch)\s+(?P<engine>youtube|google|github)\s+(?:and\s+)?search\s+(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {}),
    (re.compile(r"^open\s+search(?:\s+bar)?$", re.I),
     "open_app", {"name": "google"}),
    (re.compile(r"^search\s+(?:for\s+)?(?P<query>.+?)\s+(?:in|on)\s+(?P<engine>youtube|github|google|duckduckgo|bing)$", re.I),
     "web_search", {}),
    (re.compile(r"^search\s+(?:in|on)\s+(?P<name>youtube|you\s+tube|google|github)$", re.I),
     "open_app", {}),
    (re.compile(r"^search\s+(?:(?:in|on)\s+)?(?P<engine>youtube|github|google|duckduckgo|bing)\s+(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {}),
    (re.compile(r"^(?:search|google|look\s+up)\s+(?:(?:the\s+web|online)\s+)?(?:for\s+)?(?P<query>.+)$", re.I),
     "web_search", {"engine": "google"}),
    # Tabs / close app / exit app
    (re.compile(r"^(?:open|create|make|start)\s+(?:a\s+)?new\s+tab$|^(?:ek\s+)?naya\s+tab(?:\s+kholo)?$", re.I),
     "hotkey_action", {"action": "new_tab"}),
    (re.compile(r"^close\s+(?:this\s+|the\s+|current\s+)?tab$|^tab\s+band\s+karo$", re.I),
     "hotkey_action", {"action": "close_tab"}),
    (re.compile(r"^(?:close|exit|quit)\s+(?:(?:this|the|current|active)\s+)?(?:app|application|window)$", re.I),
     "close_app", {"name": ""}),
    (re.compile(r"^(?:close|exit|quit|kill|turn\s+off)\s+(?:(?:my|the)\s+)?(?P<name>(?!pc\b|computer\b|laptop\b|system\b|batu\b).+)$", re.I),
     "close_app", {}),
    (re.compile(r"^(?:open|launch|start|go\s+to|visit)\s+(?P<name>.+?)\s+(?:in|on|via)\s+(?P<browser>browser|brave|chrome|edge)$", re.I),
     "open_app", {}),
    (re.compile(r"^(?:open|launch|start|go\s+to|visit)\s+(?P<name>.+)$", re.I), "open_app", {}),
)

_EXACT_COMMANDS: dict[str, tuple[str, dict[str, Any]]] = {
    "backspace": ("dictation_edit", {"action": "backspace"}),
    "backspace word": ("dictation_edit", {"action": "delete_word"}),
    "backspace last word": ("dictation_edit", {"action": "delete_word"}),
    "back space": ("dictation_edit", {"action": "backspace"}),
    "back space word": ("dictation_edit", {"action": "delete_word"}),
    "delete": ("dictation_edit", {"action": "delete"}),
    "press delete": ("dictation_edit", {"action": "delete"}),
    "hit delete": ("dictation_edit", {"action": "delete"}),
    "delete button": ("dictation_edit", {"action": "delete"}),
    "delete key": ("dictation_edit", {"action": "delete"}),
    "delete word": ("dictation_edit", {"action": "delete_word"}),
    "delete last word": ("dictation_edit", {"action": "delete_word"}),
    "erase word": ("dictation_edit", {"action": "delete_word"}),
    "delete line": ("dictation_edit", {"action": "delete_line"}),
    "clear line": ("dictation_edit", {"action": "delete_line"}),
    "delete all": ("dictation_edit", {"action": "delete_all"}),
    "clear all": ("dictation_edit", {"action": "delete_all"}),
    "undo": ("dictation_edit", {"action": "undo"}),
    "select all": ("dictation_edit", {"action": "select_all"}),
    "new line": ("dictation_edit", {"action": "new_line"}),
    "next line": ("dictation_edit", {"action": "new_line"}),
    "enter": ("dictation_edit", {"action": "new_line"}),
    "press enter": ("dictation_edit", {"action": "new_line"}),
    "hit enter": ("dictation_edit", {"action": "new_line"}),
    "return": ("dictation_edit", {"action": "new_line"}),
    "copy": ("dictation_edit", {"action": "copy"}),
    "paste": ("dictation_edit", {"action": "paste"}),
    "open keyboard": ("dictation_edit", {"action": "open_keyboard"}),
    "new tab": ("hotkey_action", {"action": "new_tab"}),
    "open new tab": ("hotkey_action", {"action": "new_tab"}),
    "open a new tab": ("hotkey_action", {"action": "new_tab"}),
    "create new tab": ("hotkey_action", {"action": "new_tab"}),
    "new tab kholo": ("hotkey_action", {"action": "new_tab"}),
    "tab kholo": ("hotkey_action", {"action": "new_tab"}),
    "close tab": ("hotkey_action", {"action": "close_tab"}),
    "tab band karo": ("hotkey_action", {"action": "close_tab"}),
    "open address bar": ("hotkey_action", {"action": "address_bar"}),
    "next tab": ("hotkey_action", {"action": "next_tab"}),
    "previous tab": ("hotkey_action", {"action": "prev_tab"}),
    "switch window": ("hotkey_action", {"action": "switch_window"}),
    "minimize window": ("hotkey_action", {"action": "minimize_window"}),
    "scroll up": ("hotkey_action", {"action": "scroll_up"}),
    "scroll down": ("hotkey_action", {"action": "scroll_down"}),
    "volume up": ("hotkey_action", {"action": "volume_up"}),
    "volume down": ("hotkey_action", {"action": "volume_down"}),
    "turn down": ("hotkey_action", {"action": "volume_down"}),
    "mute": ("hotkey_action", {"action": "volume_mute"}),
    "play": ("hotkey_action", {"action": "play_pause"}),
    "pause": ("hotkey_action", {"action": "play_pause"}),
    "play pause": ("hotkey_action", {"action": "play_pause"}),
    "next song": ("hotkey_action", {"action": "next_track"}),
    "next track": ("hotkey_action", {"action": "next_track"}),
    "previous song": ("hotkey_action", {"action": "prev_track"}),
    "previous track": ("hotkey_action", {"action": "prev_track"}),
    "system info": ("sys_info", {}),
    "system status": ("sys_info", {}),
    "check battery": ("sys_info", {}),
    "check ram": ("sys_info", {}),
    "check cpu": ("sys_info", {}),
    "what time is it": ("tell_time", {}),
    "tell me the time": ("tell_time", {}),
    "what is the date": ("tell_time", {}),
    "time": ("tell_time", {}),
    "list notes": ("list_notes", {}),
    "show notes": ("list_notes", {}),
    "take a screenshot": ("take_screenshot", {}),
    "take screenshot": ("take_screenshot", {}),
    "screenshot": ("take_screenshot", {}),
    "read clipboard": ("read_clipboard", {}),
    "what did i copy": ("read_clipboard", {}),
    "go back": ("fs_back", {}),
    "show current folder": ("fs_show_current", {}),
    "git status": ("dev_cli", {"action": "git_status"}),
    "git pull": ("dev_cli", {"action": "git_pull"}),
    "open terminal here": ("dev_cli", {"action": "open_terminal"}),
    "list files": ("dev_cli", {"action": "list_files"}),
    "close": ("close_app", {"name": "it"}),
    "close it": ("close_app", {"name": "it"}),
    "close that": ("close_app", {"name": "it"}),
    "close that app": ("close_app", {"name": "it"}),
    "show numbers": ("screen_numbers", {"show": True}),
    "numbers dikhao": ("screen_numbers", {"show": True}),
    "label controls": ("screen_numbers", {"show": True}),
    "hide numbers": ("screen_numbers", {"show": False}),
    "clear numbers": ("screen_numbers", {"show": False}),
    "clear drawings": ("screen_numbers", {"show": False}),
    "clear annotations": ("screen_numbers", {"show": False}),
    "numbers hatao": ("screen_numbers", {"show": False}),
    "inspect screen": ("screen_inspect", {}),
    "what is on screen": ("screen_inspect", {}),
    "read screen": ("screen_inspect", {}),
    "screen padho": ("screen_inspect", {}),
    "list routines": ("routine_list", {}),
    "show routines": ("routine_list", {}),
}

_CONFIRM_SET = frozenset(("confirm", "yes confirm", "confirm please", "yes", "yes please", "yeah"))
_CANCEL_SET = frozenset(("cancel", "never mind", "abort", "no cancel", "no"))
_DICTATION_ON = frozenset((
    "start typing", "start typing on screen", "type on screen", "type on the screen",
    "type this", "dictation mode", "dictation on",
))
_DICTATION_OFF = frozenset((
    "stop typing", "stop typing on screen", "stop type", "exit typing",
    "end typing", "command mode", "dictation off",
))
_SLEEP_SET = frozenset(("sleep", "go to sleep", "sleep mode"))
_WHISPER_ON = frozenset(("whisper mode", "whisper mode on", "enable whisper mode"))
_WHISPER_OFF = frozenset(("normal mode", "whisper mode off", "disable whisper mode"))
_VOICE_ON = frozenset(("voice feedback on", "voice on", "enable voice", "speak on"))
_VOICE_OFF = frozenset(("voice feedback off", "voice off", "disable voice", "speak off", "be quiet"))
_DRY_RUN_ON = frozenset(("dry run mode", "dry run on", "enable dry run", "preview mode on"))
_DRY_RUN_OFF = frozenset(("dry run off", "disable dry run", "live click mode"))
_PING_SET = frozenset(("are you listening", "listening", "you listening"))
_EXIT_SET = frozenset(("exit batu", "quit batu", "close batu", "stop listening", "bye batu", "goodbye batu"))
_HELP_SET = frozenset(("help", "what can you do", "list commands", "show commands"))
_WAKE_SET = frozenset((
    "hello batu", "hey batu", "hi batu", "hey bato", "hey batto", "hey bathu",
    "hey jarvis", "wake up",
))

_FILLER_PREFIX_RE = re.compile(
    r"^(?:uh+|um+|ah+|oh+|ok(?:ay)?|well|like|so|now|please|"
    r"hey\s+jarvis|hey\s+batu|hello\s+batu|batu|"
    r"i\s+said(?:\s+to)?|i\s+want(?:\s+you)?\s+to|"
    r"could\s+you(?:\s+please)?|can\s+you(?:\s+please)?|"
    r"would\s+you(?:\s+please)?|just)\b[,:\s]*",
    re.IGNORECASE,
)


def _clean_utterance(text: str) -> str:
    # Run phonetic repair BEFORE filler prefix removal so "batu face"/"batu space" -> "backspace"
    out = apply_voice_phonetics(text.strip(" .!?,"))
    for _ in range(3):
        nxt = _FILLER_PREFIX_RE.sub("", out).strip(" .!?,")
        if not nxt or nxt == out:
            break
        out = nxt
    out = apply_voice_phonetics(out)
    return out.strip(" .!?,")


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
                        dest_k = "name" if k == "hi_name" else ("target" if k == "hi_target" else k)
                        val = v.strip()
                        if dest_k == "count":
                            merged[dest_k] = normalize_word_count(val)
                            continue
                        if dest_k == "target" and tool == "screen_click_target" and val.isdigit():
                            val = f"#{val}"
                        merged[dest_k] = val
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
        if low in _VOICE_ON:
            return RouteResult(kind="voice_feedback", whisper_delta=True, reply="Voice feedback ON.", raw=raw)
        if low in _VOICE_OFF:
            return RouteResult(kind="voice_feedback", whisper_delta=False, reply="Voice feedback OFF.", raw=raw)
        if low in _DRY_RUN_ON:
            return RouteResult(kind="dry_run", whisper_delta=True, reply="Dry-run click preview ON.", raw=raw)
        if low in _DRY_RUN_OFF:
            return RouteResult(kind="dry_run", whisper_delta=False, reply="Dry-run click preview OFF (live).", raw=raw)
        if low in _PING_SET:
            return RouteResult(kind="ping", reply="Yes, I am listening.", raw=raw)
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
                    "Commands: open <app|youtube|browser> | close <app|settings|vscode|claude|antigravity> | "
                    "go to browser and search <q> | open desktop/downloads | list files | find file <q> | "
                    "start typing / stop typing | whisper mode | git status | shut down pc | exit batu"
                ),
                raw=raw,
            )

        # Preserve full phrase for one-shot typing / raw CLI / learning / routine saving
        single_override = None
        if re.match(r"^type(?:[\s,:]+|$)", low) or any(
            low.startswith(head) for head in ("run command ", "replace ", "save routine ", "create routine ")
        ):
            single_override = self.parse_single(cleaned)
        if single_override is not None:
            return RouteResult(kind="steps", steps=(single_override,), raw=raw)

        clauses: Sequence[str] = _CHAIN_SPLIT_RE.split(cleaned)
        parsed: list[ParsedStep] = []
        for clause in clauses:
            step = self.parse_single(clause)
            should_try_split = (
                step is None
                or (step.tool in ("open_app", "close_app") and _APP_MULTI_CLAUSE_RE.search(clause) is not None)
            )
            if should_try_split and _SOFT_CHAIN_SPLIT_RE.search(clause):
                sub_clauses = [c.strip() for c in _SOFT_CHAIN_SPLIT_RE.split(clause) if c.strip()]
                if len(sub_clauses) >= 2:
                    sub_steps = [self.parse_single(sc) for sc in sub_clauses]
                    if all(st is not None for st in sub_steps):
                        parsed.extend(st for st in sub_steps if st is not None)
                        continue
            if step is None:
                return RouteResult(kind="unknown", reply=f"Not understood: {raw}", raw=raw)
            parsed.append(step)
        return RouteResult(kind="steps", steps=tuple(parsed), raw=raw)

"""Spoken fumble/disfluency cleaner, phonetic accent repairs & conversational self-corrections."""
from __future__ import annotations

import re
from typing import Mapping, Optional

_WORD_NUMBERS: Mapping[str, str] = {
    "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

_FILLER_LEAD_RE = re.compile(
    r"^(?:uh+|um+|er+|ah+|hmm+|oh+|ok(?:ay)?|well|like|actually|basically|you\s+know|i\s+mean|so)\b[,:\s]+",
    re.IGNORECASE,
)
_SELF_CORRECT_RE = re.compile(
    r"^.+?\b(?:wait\s+no|no\s+wait|sorry\s+no|i\s+meant?|actually\s+no|nahi\s+matlab)\b[,:\s]+(?P<rest>.+)$",
    re.IGNORECASE,
)
# Partial stutter followed by completed word: "back v, back space" -> "back space", "op-, open" -> "open"
_PARTIAL_STUTTER_RE = re.compile(
    r"\b(?P<p>[a-z]{1,4})(?:\s+[a-z]{1,2})?\s*[,\-]+\s*(?P<full>(?P=p)[a-z]+)\b",
    re.IGNORECASE,
)
# Truncated restart fragment before backspace/delete/open/close: "back v, backspace" -> "backspace"
_TRUNCATED_LEAD_RE = re.compile(
    r"^(?:back\s+[a-z]|next|best|batu|and|so)\s*[,]+\s*(?=(?:back\s*space|backspace|delete|open|close|search|type)\b)",
    re.IGNORECASE,
)
_REPEAT_WORD_RE = re.compile(r"\b([a-z0-9]+)\s+\1\b", re.IGNORECASE)

# High-confidence Whisper Indian/accent command mishears verified against real user speech logs
_PHONETIC_COMMAND_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:batu\s+face|batu\s+space|back\s+face|back\s+space)\b", re.I), "backspace"),
    (re.compile(r"^next\s+page(?=\s+(?:\d+|one|two|three|four|five)\s+wor(?:d|ld)s?$)", re.I), "backspace"),
    (re.compile(r"^(?:next\s+vscode|next\s+vsc|best\s+vsc|best\s+piece|back\s+piece)\b", re.I), "backspace"),
    (re.compile(r"\b(backspace|delete)\b(?:\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten))?\s+\bworld\b", re.I),
     lambda m: f"{m.group(1)} {(m.group(2) + ' ') if m.group(2) else ''}word"),  # type: ignore[arg-type]
    (re.compile(r"\b(close|open|new|next|previous|switch)\s+10\b", re.I), r"\1 tab"),
    (re.compile(r"^(?:open\s+(?:a\s+)?)?new\s+(?:dev|dab|dabbed|stamp|dad|tag|tap|tabbed|temp|step)$", re.I), "new tab"),
    (re.compile(r"\b(close|next|previous|switch)\s+(?:dev|dab|dabbed|stamp|dad|tap|tag|gem)\b", re.I), r"\1 tab"),
    (re.compile(r"^close\s+breathe$", re.I), "close brave"),
    (re.compile(r"^(?:deludor|the\s+leader|dill\s+it|del\s+it)$", re.I), "delete"),
    (re.compile(r"^remove\s+all(?:\s+(?:the|of\s+the))?\s+(?:text|test|words)$", re.I), "delete all"),
    (re.compile(r"^remove\s+(?:the|this)\s+(?:text|test)$", re.I), "delete line"),
)

_RETRY_LEARN_RE = re.compile(
    r"^(?:no[, ]+(?:i\s+(?:said|meant)|batu[, ]+i\s+(?:said|meant))|i\s+said|i\s+meant|"
    r"nahi[, ]+maine(?:\s+bola(?:\s+tha)?)?)\s+(?P<intended>.+?)(?:\s+bola(?:\s+tha)?)?$",
    re.IGNORECASE,
)


def clean_fumbles(text: str, *, preserve_literal_type: bool = True) -> str:
    """Clean spoken hesitation fillers, stutters, and mid-sentence self-corrections."""
    out = re.sub(r"\s+", " ", (text or "").strip())
    if not out:
        return ""

    # Preserve content after explicit 'type ...' or 'replace ... with ...' after stripping leading fillers
    for _ in range(4):
        nxt = _FILLER_LEAD_RE.sub("", out).strip(" ,")
        if not nxt or nxt == out:
            break
        out = nxt

    low = out.lower()
    if preserve_literal_type and (
        low.startswith(("type ", "type,", "type:", "replace ", "save routine ", "run command "))
    ):
        return out

    m_sc = _SELF_CORRECT_RE.match(out)
    if m_sc and m_sc.group("rest").strip():
        out = m_sc.group("rest").strip()

    out = _TRUNCATED_LEAD_RE.sub("", out).strip(" ,")
    out = _PARTIAL_STUTTER_RE.sub(r"\2", out)
    for _ in range(3):
        collapsed = _REPEAT_WORD_RE.sub(r"\1", out)
        if collapsed == out:
            break
        out = collapsed
    return re.sub(r"\s+", " ", out).strip(" ,")


def apply_voice_phonetics(text: str) -> str:
    """Repair common Whisper phonetic/accent mishears safely across English/Indian-English commands."""
    out = clean_fumbles(text)
    if not out:
        return ""
    low = out.lower()
    if low.startswith(("type ", "type,", "type:", "replace ", "save routine ", "run command ")):
        return out
    for pat, repl in _PHONETIC_COMMAND_RULES:
        out = pat.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


def normalize_word_count(raw_count: str) -> int:
    """Convert spoken digit or number word ('three'/'3') to int (clamped 1..25)."""
    tok = (raw_count or "").strip().lower()
    if tok in _WORD_NUMBERS:
        tok = _WORD_NUMBERS[tok]
    try:
        return max(1, min(25, int(tok)))
    except ValueError:
        return 1


def parse_spoken_repair(text: str) -> Optional[str]:
    """Extract intended command if user says 'no, I said <command>' / 'nahi maine <cmd> bola'."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip(" .!?"))
    m = _RETRY_LEARN_RE.match(cleaned)
    if not m:
        return None
    intended = m.group("intended").strip(" .!?\"'")
    return intended or None

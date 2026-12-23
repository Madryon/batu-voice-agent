"""Credential redactor & anti-homoglyph text normalizer adapted from audited Freefall (MIT).

Copyright (c) 2026 Ankit (@Madryon) — Batu Voice Agent.
Includes safety primitives adapted from walidboulanouar/freefall (MIT License).
"""
from __future__ import annotations

import os
import re
import unicodedata
from typing import Iterable, Mapping, Optional

MARK = "[redacted]"
MAX_SCAN = 64 * 1024
_MIN_SECRET_LEN = 8

_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "OPENAI_API_KEYS",
    "GEMINI_API_KEY",
    "GEMINI_API_KEYS",
    "GROQ_API_KEY",
    "GROQ_API_KEYS",
    "XAI_API_KEY",
    "XAI_API_KEYS",
    "GROK_XAI_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_API_KEYS",
    "ANTHROPIC_API_KEY",
    "BATU_PEER_TOKEN",
    "BATU_MCP_TOKEN",
)
_SECRET_SUFFIXES = ("_API_KEY", "_API_KEYS", "_KEY", "_TOKEN", "_SECRET")
_extra_secret_envs: set[str] = set()

_AUTH_SCHEMES = (
    r"(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA"
    r"|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)"
)
_TOKEN_RE = re.compile(r"\S+")

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}", re.I), rf"\1 {MARK}"),
    (re.compile(rf"(authorization\"?\s*[:=]\s*\"?{_AUTH_SCHEMES}\s+)[^\s\"',;&}}]{{6,}}", re.I), rf"\1{MARK}"),
    (
        re.compile(
            r"([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature"
            r"|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)"
            r"[^&\s\"'<>]+",
            re.I,
        ),
        rf"\1{MARK}",
    ),
    (
        re.compile(
            rf"((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)\"?\s*[:=]\s*\"?)"
            rf"(?!Bearer\b|Basic\b|{_AUTH_SCHEMES}\b)[^\s\"',;&}}]{{6,}}",
            re.I,
        ),
        rf"\1{MARK}",
    ),
    (
        re.compile(r"(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)\"?\s*=\s*\"?)[^\s\"',;&}]{6,}", re.I),
        rf"\1{MARK}",
    ),
    # Common LLM/API provider key formats (OpenAI, OpenRouter, Anthropic, Groq, Google, Vercel, Slack, JWT)
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), MARK),
    (re.compile(r"\bgsk_[A-Za-z0-9_\-]{8,}"), MARK),
    (re.compile(r"\bvck_[A-Za-z0-9_\-]{12,}"), MARK),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}"), MARK),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), MARK),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"), MARK),
)

_INVISIBLE_RE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0]"
)

_LOOKALIKES = str.maketrans({
    "а": "a", "в": "b", "е": "e", "ё": "e", "з": "3", "і": "i", "ї": "i", "ј": "j",
    "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
    "х": "x", "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w", "һ": "h", "ӏ": "l",
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v", "ο": "o",
    "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "А": "A", "В": "B", "Е": "E", "З": "3", "І": "I", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X",
})


def remember_secret_env(name: str) -> None:
    """Register an environment variable name whose value must always be redacted."""
    clean = str(name or "").strip()
    if clean:
        _extra_secret_envs.add(clean)


def _scrub_url_credentials(match: re.Match[str]) -> str:
    token = match.group(0)
    start = token.find("://")
    if start < 0:
        return token
    at = token.rfind("@")
    if at < start + 3:
        return token
    return token[: start + 3] + MARK + token[at:]


def _configured_secrets(env: Optional[Mapping[str, str]], extra_values: Iterable[str]) -> list[str]:
    source = os.environ if env is None else env
    names = set(_SECRET_ENV_NAMES) | _extra_secret_envs
    for k in source:
        upper = k.upper()
        if any(upper.endswith(sfx) for sfx in _SECRET_SUFFIXES):
            names.add(k)
    vals: set[str] = set()
    for name in names:
        raw = source.get(name, "")
        if not raw:
            continue
        for item in re.split(r"[\s,;]+", raw.strip()):
            if len(item) >= _MIN_SECRET_LEN:
                vals.add(item)
    for item in extra_values:
        s = str(item or "").strip()
        if len(s) >= _MIN_SECRET_LEN:
            vals.add(s)
    return sorted(vals, key=len, reverse=True)


def redact(
    text: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Replace API keys, Bearer headers, JWTs, URL credentials & env secrets with [redacted]."""
    if not text:
        return text
    out = str(text)[:MAX_SCAN]
    if "://" in out and "@" in out:
        out = _TOKEN_RE.sub(lambda m: _scrub_url_credentials(m) if "://" in m.group(0) and "@" in m.group(0) else m.group(0), out)
    for secret in _configured_secrets(env, extra_secrets):
        if secret in out:
            out = out.replace(secret, MARK)
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)
    return out


def strip_invisible(text: str) -> str:
    """Strip zero-width and directional format marks used to obfuscate risky button labels or shell lines."""
    if not text:
        return ""
    return _INVISIBLE_RE.sub("", text)


def normalize_security_text(text: str, *, fold_homoglyphs: bool = False) -> str:
    """Normalize Unicode NFKD text (optionally folding Cyrillic/Greek homoglyphs to Latin)."""
    cleaned = strip_invisible(text or "").casefold()
    if fold_homoglyphs:
        cleaned = cleaned.translate(_LOOKALIKES)
    decomposed = unicodedata.normalize("NFKD", cleaned)
    # Strip Latin/Greek/Cyrillic combining diacritics (U+0300..U+036F) while preserving Indic vowel signs
    stripped = "".join(ch for ch in decomposed if not (0x0300 <= ord(ch) <= 0x036F))
    return " ".join(unicodedata.normalize("NFKC", stripped).split())


def security_readings(text: str) -> tuple[str, ...]:
    """Return raw-normalized and homoglyph-folded security views without duplicates."""
    a = normalize_security_text(text, fold_homoglyphs=False)
    b = normalize_security_text(text, fold_homoglyphs=True)
    return (a,) if a == b else (a, b)

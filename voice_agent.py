#!/usr/bin/env python3
"""Voice & text controlled multi-Brave / Chromium agent "Batu" (English + Hindi + Hinglish).

Setup:
    1. pip install -r requirements.txt
    2. python -m playwright install chromium   (optional when using local Brave browser)
    3. Offline STT: place faster-whisper model in data/models/ (or run --download-model whisper-small)
       OR Cloud API: run `set groq key <KEY>` / `set gemini key <KEY>` (28/day per-key quota rotation)
    4. Optional Tier-2 local LLM: ollama pull qwen2.5:3b (auto-unloads idle)
    5. Run: python voice_agent.py   (--text, --browser brave|brave-tor|chromium, --selftest, --doctor)
"""
from __future__ import annotations

import argparse
import array
import concurrent.futures
import ctypes
import datetime as dt
import functools
import gc
import hashlib
import importlib
import importlib.util
import io
import json
import logging
import logging.handlers
import math
import os
import platform
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import (Any, Callable, Iterable, Iterator, Mapping, NamedTuple,
                    Optional, Protocol, Sequence, TypeVar)
from urllib.parse import quote_plus, urlparse

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
LOGS_DIR = DATA_DIR / "logs"
PROFILE_DIR = DATA_DIR / "browser_profile"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
DEBUG_DIR = DATA_DIR / "debug"
PROFILE_JSON_PATH = DATA_DIR / "profile.json"
NOTES_PATH = DATA_DIR / "notes.md"
BRAVE_PROFILES_DIR = DATA_DIR / "brave_profiles"
API_KEYS_PATH = DATA_DIR / "api_keys.json"
QUOTA_STATE_PATH = DATA_DIR / "quota_state.json"
PLAN_CACHE_PATH = DATA_DIR / "plan_cache.json"
ENV_PATH = BASE_DIR / ".env"

EXIT_OK, EXIT_RUNTIME, EXIT_STARTUP = 0, 1, 2
_PRINT_LOCK = threading.Lock()
_ENV_PLACEHOLDERS = frozenset({"", "your_key_here", "your_gemini_key", "your_groq_key", "paste_key_here", "changeme", "xxx", "none"})


def _clean_env_val(raw: str) -> str:
    v = raw.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
        v = v[1:-1].strip()
    elif "#" in v:
        v = v.split("#", 1)[0].strip()
    return "" if v.lower() in _ENV_PLACEHOLDERS else v


def load_env_map(path: Optional[Path] = ENV_PATH) -> dict[str, str]:
    """Parse key=value pairs from a local .env file using Python stdlib only."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("export "):
                s = s[7:].strip()
            if "=" not in s:
                continue
            k, v = s.split("=", 1)
            key = k.strip()
            if key:
                val = _clean_env_val(v)
                if val:
                    out[key] = val
    except OSError:
        pass
    return out


def mask_secret(value: str) -> str:
    """Return a non-recoverable masked key label safe for console output and JSON state."""
    clean = value.strip()
    if len(clean) <= 8:
        return "***"
    return f"{clean[:4]}...{clean[-4:]}"


def say(message: str) -> None:
    """CLI output to the user (clears any active inline level meter line)."""
    with _PRINT_LOCK:
        if sys.stdout.isatty():
            print(f"\r\033[2K{message}", flush=True)
        else:
            print(message, flush=True)


def say_error(message: str) -> None:
    """CLI error output to the user."""
    with _PRINT_LOCK:
        if sys.stdout.isatty():
            print(f"\r\033[2KError: {message}", file=sys.stderr, flush=True)
        else:
            print(f"Error: {message}", file=sys.stderr, flush=True)


def nfc(text: str) -> str:
    """Normalize Unicode to NFC for reliable Devanagari comparisons."""
    return unicodedata.normalize("NFC", text)


# =============================================================================
# 1. CONFIG DATACLASSES + EDITABLE INTENTS
# =============================================================================
@dataclass(frozen=True)
class AudioConfig:
    """Microphone capture, calibration, and resampling settings."""
    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms at 16 kHz (native Silero VAD frame size)
    channels: int = 1
    queue_blocks: int = 128
    device: Optional[int | str] = None
    calibration_s: float = 1.5
    target_speech_rms: float = 2800.0
    max_auto_gain: float = 32.0
    quiet_warn_rms: float = 4.0
    clip_warn_peak: int = 32000
    live_meter: bool = True


@dataclass(frozen=True)
class VADConfig:
    """Voice activity detection and segmentation settings."""
    backend: str = "auto"  # auto | silero | webrtcvad | adaptive
    silero_threshold: float = 0.34
    silero_neg_threshold: float = 0.20
    webrtcvad_mode: int = 2
    silence_ms: int = 550
    trailing_silence_ms: int = 320
    min_speech_ms: int = 192
    max_utterance_s: float = 15.0
    preroll_ms: int = 512  # 16 frames * 32 ms


@dataclass(frozen=True)
class STTConfig:
    """Speech-to-text settings. Multilingual Whisper preferred; Vosk English-only fallback."""
    engine: str = "auto"  # auto | whisper | vosk
    language: str = "auto"  # auto | en | hi
    whisper_model_dirs: tuple[Path, ...] = (
        MODELS_DIR / "faster-whisper-large-v3-turbo",
        MODELS_DIR / "faster-whisper-medium",
        MODELS_DIR / "faster-whisper-small",
        MODELS_DIR / "faster-whisper-base",
    )
    vosk_model_dirs: tuple[Path, ...] = (
        MODELS_DIR / "vosk-model-small-en-in-0.4",
        MODELS_DIR / "vosk-model-small-en-us-0.15",
    )
    max_consecutive_errors: int = 5
    beam_size: int = 1
    temperature: float = 0.0
    condition_on_previous_text: bool = False
    max_compression_ratio: float = 2.4
    min_avg_logprob: float = -1.0
    max_no_speech_prob: float = 0.7
    min_lang_prob: float = 0.15


@dataclass(frozen=True)
class NLUConfig:
    """Language-understanding thresholds."""
    fuzzy_threshold: float = 85.0
    min_confidence: float = 0.60
    clarify_threshold: float = 0.48
    site_fuzzy_threshold: float = 80.0


@dataclass(frozen=True)
class BrowserConfig:
    """Browser, site and search-engine settings."""
    headless: bool = False
    profile_dir: Path = PROFILE_DIR
    screenshots_dir: Path = SCREENSHOTS_DIR
    viewport_width: int = 1280
    viewport_height: int = 800
    default_scroll_px: int = 600
    small_scroll_px: int = 300
    action_timeout_ms: int = 8000
    nav_timeout_ms: int = 20000
    call_timeout_s: float = 45.0
    start_timeout_s: float = 90.0
    search_engine: str = "duckduckgo"
    search_engines: Mapping[str, str] = field(default_factory=lambda: {
        "duckduckgo": "https://duckduckgo.com/?q={query}",
        "google": "https://www.google.com/search?q={query}",
        "youtube": "https://www.youtube.com/results?search_query={query}",
    })
    sites: Mapping[str, str] = field(default_factory=lambda: {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "github": "https://github.com",
        "gmail": "https://mail.google.com",
        "wikipedia": "https://www.wikipedia.org",
        "reddit": "https://www.reddit.com",
        "stack overflow": "https://stackoverflow.com",
        "linkedin": "https://www.linkedin.com",
    })


@dataclass(frozen=True)
class LLMConfig:
    """Local Ollama & OpenAI-compatible offline server settings (tuned for low idle RAM on 16 GB hosts)."""
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11434"
    local_openai_urls: tuple[str, ...] = ("http://127.0.0.1:8080", "http://127.0.0.1:1234")
    preferred_models: tuple[str, ...] = ("qwen2.5:3b", "qwen3:1.7b", "qwen2.5:7b", "llama3.2:3b")
    probe_timeout_s: float = 0.5
    probe_cooldown_s: float = 30.0
    timeout_s: float = 20.0
    max_steps: int = 6
    history_turns: int = 5
    keep_alive: str = "2m"
    num_ctx: int = 2048


@dataclass(frozen=True)
class APIConfig:
    """Optional Gemini / Groq key rotation (30 RPM pace + generous daily cap), offline toggle, and local plan cache."""
    gemini_model: str = "gemini-2.5-flash"
    groq_chat_model: str = "llama-3.3-70b-versatile"
    groq_stt_model: str = "whisper-large-v3-turbo"
    rpm_limit_per_key: int = 28
    daily_limit_per_key: int = 1500
    cooldown_s: float = 65.0
    timeout_s: float = 8.0
    provider_order: tuple[str, ...] = ("gemini", "groq", "ollama", "local_openai")
    keys_path: Path = API_KEYS_PATH
    quota_path: Path = QUOTA_STATE_PATH
    plan_cache_path: Path = PLAN_CACHE_PATH
    plan_cache_max_entries: int = 250
    stt_idle_unload_s: float = 900.0
    auto_cloud_stt: bool = True
    offline_mode: bool = False


@dataclass(frozen=True)
class BrowserPoolConfig:
    """Multi-Brave / Brave-Tor / Chromium lazy pool settings."""
    mode: str = "auto"  # auto | brave | brave-tor | chromium
    lazy_start: bool = True
    brave_profiles_dir: Path = BRAVE_PROFILES_DIR
    max_browsers: int = 4
    tor_wait_s: float = 15.0


@dataclass(frozen=True)
class TTSConfig:
    """Offline voice feedback settings."""
    enabled: bool = True
    rate: int = 175
    piper_bin: str = "piper"


@dataclass(frozen=True)
class LoggingConfig:
    """Log file and JSONL event log settings."""
    log_dir: Path = LOGS_DIR
    filename: str = "agent.log"
    events_filename: str = "events.jsonl"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 5


@dataclass(frozen=True)
class AgentConfig:
    """Top-level configuration."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    nlu: NLUConfig = field(default_factory=NLUConfig)
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    wake_word: Optional[str] = None  # Off by default; set via --wake-word NAME
    debug_audio: bool = False
    profile_path: Path = PROFILE_JSON_PATH
    notes_path: Path = NOTES_PATH
    api: APIConfig = field(default_factory=APIConfig)
    browser_pool: BrowserPoolConfig = field(default_factory=BrowserPoolConfig)


@dataclass(frozen=True)
class IntentDef:
    """Declarative Tier-1 intent definition (runs on transliterated Hinglish text)."""
    name: str
    tool: str
    patterns: tuple[str, ...]
    phrases: tuple[str, ...] = ()
    fixed_args: Mapping[str, Any] = field(default_factory=dict)
    help_text: str = ""


_KEYS_ALT = ("enter|return|escape|tab|space|backspace|up|down|left|right|page up|page down|"
             "upar|neeche")

# ONE editable Tier-1 table. Specific intents first; greedy open_site/search last.
INTENTS: tuple[IntentDef, ...] = (
    IntentDef("exit", "exit_agent",
              (r"(?:stop listening|exit|quit|goodbye|shut ?down|program band karo|band kar do)",),
              ("stop listening", "goodbye", "shut down", "program band karo"),
              help_text="stop listening | exit | quit | shut down | program band karo"),
    IntentDef("pause", "pause_agent",
              (r"(?:pause|ruko|thodi der ruko|sleep)",),
              ("pause", "ruko"),
              help_text="pause | ruko"),
    IntentDef("resume", "resume_agent",
              (r"(?:resume|chalu karo|shuru karo|wake up)",),
              ("resume", "chalu karo"),
              help_text="resume | chalu karo"),
    IntentDef("help", "help",
              (r"(?:help|what can you do|show commands|madad|kya kar sakte ho|who are you|tum kaun ho)",),
              ("what can you do", "show commands", "madad", "kya kar sakte ho"),
              help_text="help | what can you do | madad"),
    IntentDef("tell_time", "tell_time",
              (r"(?:what(?:'s| is) the time|tell(?: me)?(?: the)? time|kya time hua(?: hai)?|"
               r"time kya hua(?: hai)?|samay kya hua(?: hai)?|kitne baje(?: hain)?)",),
              ("what is the time", "tell time", "kya time hua hai"),
              {"kind": "time"},
              "what time is it | time kya hua hai"),
    IntentDef("tell_date", "tell_time",
              (r"(?:what(?:'s| is) the date|today'?s date|aaj (?:ki|kee) tareekh|aaj kya din hai|"
               r"date kya hai)",),
              ("what is the date", "today's date", "aaj ki tareekh"),
              {"kind": "date"},
              "what is the date | aaj ki tareekh"),
    IntentDef("screenshot", "screenshot",
              (r"(?:take (?:a )?screen ?shot|screen ?shot(?: lo| le lo)?|capture (?:the )?screen)",),
              ("take a screenshot", "capture screen", "screenshot lo"),
              help_text="take a screenshot | screenshot lo"),
    IntentDef("summarize_page", "summarize_page",
              (r"(?:summarize(?: this| the)? page|page summarize karo|is page ka sar batao|"
               r"summary batao)",),
              ("summarize page", "summarize this page", "summary batao"),
              help_text="summarize page | page summarize karo"),
    IntentDef("read_page", "read_page",
              (r"(?:read(?: this| the)? page|page padho|is page ko padho)",),
              ("read page", "read this page", "page padho"),
              help_text="read page | page padho"),
    IntentDef("video_play", "video_control",
              (r"(?:play(?: the)? video|video chalao|video play karo|resume video)",),
              ("play video", "video chalao"),
              {"action": "play"},
              "play video | video chalao"),
    IntentDef("video_pause", "video_control",
              (r"(?:pause(?: the)? video|video roko|video pause karo)",),
              ("pause video", "video roko"),
              {"action": "pause"},
              "pause video | video roko"),
    IntentDef("video_fullscreen", "video_control",
              (r"(?:fullscreen|full screen|video fullscreen karo|full screen karo)",),
              ("fullscreen", "full screen"),
              {"action": "fullscreen"},
              "fullscreen | full screen karo"),
    IntentDef("video_seek", "video_control",
              (r"(?:seek|skip) (?P<direction>forward|back|backward)(?: (?P<seconds>\d+) ?s(?:ec(?:onds?)?)?)?",
               r"video (?P<seconds>\d+) second (?P<direction>aage|peeche) karo"),
              (),
              {"action": "seek"},
              "seek forward|back [seconds] | video 10 second aage|peeche karo"),
    IntentDef("set_volume", "set_volume",
              (r"(?P<mode>awaaz badhao|awaaz kam karo)",
               r"(?P<mode>mute|unmute)(?: volume| audio| awaaz)?",
               r"(?:volume|awaaz) (?P<mode>up|down|badhao|kam karo|mute|unmute)",
               r"(?:set )?volume(?: to)? (?P<level>\d{1,3}) ?%?"),
              ("mute", "unmute", "volume up", "volume down", "awaaz badhao", "awaaz kam karo"),
              help_text="volume up|down|mute|50 | awaaz badhao|kam karo"),
    IntentDef("set_timer", "set_timer",
              (r"(?:set (?:a )?timer for|timer lagao) (?P<amount>\d+) (?P<unit>seconds?|secs?|minutes?|mins?)",
               r"(?P<amount>\d+) (?P<unit>seconds?|secs?|minutes?|mins?) ka timer(?: lagao)?"),
              (),
              help_text="set timer for <N> seconds|minutes | <N> minutes ka timer lagao"),
    IntentDef("take_note", "take_note",
              (r"(?:take (?:a )?note|note likho|note karo) (?P<text>.+)",),
              (),
              help_text="take a note <text> | note likho <text>"),
    IntentDef("scroll_top", "scroll",
              (r"(?:scroll (?:all the way )?(?:to )?(?:the )?top(?: of (?:the )?page)?|"
               r"go to (?:the )?top|sabse upar(?: jao| scroll karo)?)",),
              ("scroll to top", "sabse upar"),
              {"direction": "top"},
              "scroll to top | sabse upar"),
    IntentDef("scroll_bottom", "scroll",
              (r"(?:scroll (?:all the way )?(?:to )?(?:the )?bottom(?: of (?:the )?page)?|"
               r"go to (?:the )?bottom|sabse neeche(?: jao| scroll karo)?)",),
              ("scroll to bottom", "sabse neeche"),
              {"direction": "bottom"},
              "scroll to bottom | sabse neeche"),
    IntentDef("scroll_down", "scroll",
              (r"(?:scroll down|page down)(?: (?P<amount>a bit|a little bit|a little|slightly|thoda(?: sa)?))?",
               r"(?:(?P<amount>thoda(?: sa)?) )?neeche(?: (?:scroll karo|jao))?",
               r"neeche (?:scroll karo|jao) (?P<amount>thoda(?: sa)?)"),
              ("scroll down", "page down", "neeche scroll karo"),
              {"direction": "down"},
              "scroll down [a bit] | neeche scroll karo"),
    IntentDef("scroll_up", "scroll",
              (r"(?:scroll up|page up)(?: (?P<amount>a bit|a little bit|a little|slightly|thoda(?: sa)?))?",
               r"(?:(?P<amount>thoda(?: sa)?) )?upar(?: (?:scroll karo|jao))?",
               r"upar (?:scroll karo|jao) (?P<amount>thoda(?: sa)?)"),
              ("scroll up", "page up", "upar scroll karo"),
              {"direction": "up"},
              "scroll up [a bit] | upar scroll karo"),
    IntentDef("back", "back",
              (r"(?:go back|back|previous page|go to (?:the )?previous page|navigate back|"
               r"(?:peeche|wapas) jao|wapas)",),
              ("go back", "previous page", "peeche jao", "wapas jao"),
              help_text="go back | previous page | peeche jao | wapas jao"),
    IntentDef("forward", "forward",
              (r"(?:go forward|forward|next page|go to (?:the )?next page|navigate forward|aage jao)",),
              ("go forward", "next page", "aage jao"),
              help_text="go forward | next page | aage jao"),
    IntentDef("reload", "reload",
              (r"(?:refresh|reload)(?: the)?(?: page)?|(?:page )?(?:refresh|reload|taza) karo",),
              ("refresh the page", "reload the page", "refresh karo", "reload karo"),
              help_text="refresh | reload [the page] | refresh karo"),
    IntentDef("new_tab_site", "tabs",
              (r"(?:open )?(?:a )?new tab (?:with|to|and go to|and open|and visit) (?P<site>.+)",
               r"new tab (?:me|mein) (?P<site>.+?) (?:kholo|chalao|open karo)",
               r"naya tab (?:me|mein) (?P<site>.+?) (?:kholo|chalao|open karo)"),
              (),
              {"action": "new"},
              "new tab with <site> | new tab me <site> kholo"),
    IntentDef("new_tab", "tabs",
              (r"(?:open )?(?:a )?new tab|(?:naya|new) tab(?: kholo)?",),
              ("new tab", "open a new tab", "naya tab", "naya tab kholo"),
              {"action": "new"},
              "new tab | naya tab kholo"),
    IntentDef("close_all_tabs", "tabs",
              (r"close all tabs|saare tab band karo|sabhi tab band karo",),
              ("close all tabs", "saare tab band karo"),
              {"action": "close_all"},
              "close all tabs | saare tab band karo"),
    IntentDef("close_tab", "tabs",
              (r"close (?:the |this |current |the current )?tab|tab band karo",),
              ("close tab", "close this tab", "tab band karo"),
              {"action": "close"},
              "close tab | tab band karo"),
    IntentDef("next_tab", "tabs",
              (r"(?:next tab|switch tab|switch to (?:the )?next tab|agla tab)",),
              ("next tab", "switch tab", "agla tab"),
              {"action": "next"},
              "next tab | switch tab | agla tab"),
    IntentDef("prev_tab", "tabs",
              (r"(?:previous tab|switch to (?:the )?previous tab|pichla tab)",),
              ("previous tab", "pichla tab"),
              {"action": "prev"},
              "previous tab | pichla tab"),
    IntentDef("switch_tab_n", "tabs",
              (r"(?:switch to |go to )?tab (?:number )?(?P<index>\d+)",
               r"(?P<index>\d+)(?:st|nd|rd|th)? tab (?:par|pe) jao"),
              (),
              {"action": "switch"},
              "switch to tab <N>"),
    IntentDef("click_nth", "click_nth",
              (r"(?:(?:click|open|kholo|dabao|chalao)(?: on)?(?: the)? )?(?P<ordinal>first|second|third|fourth|fifth|"
               r"pehla|dusra|teesra|chautha|panchva|\d+(?:st|nd|rd|th)?) "
               r"(?P<role>result|link|button|video)(?: (?:kholo|dabao|chalao|click karo))?",),
              (),
              help_text="click first|second|third result | pehla|dusra|teesra result"),
    IntentDef("press_key", "press_key",
              (rf"(?:press|hit) (?:the )?(?:arrow )?(?P<key>{_KEYS_ALT})(?: arrow)?(?: key)?",
               rf"(?P<key>{_KEYS_ALT})(?: arrow)?(?: key)? dabao"),
              (),
              help_text="press | hit enter|escape|tab|space|up|down | enter dabao"),
    IntentDef("click_text", "click_text",
              (r"click karo (?:on |par |pe )?(?:the )?(?P<text>.+)",
               r"(?P<text>.+?) (?:par|pe) click karo",
               r"click (?:on )?(?:the )?(?P<text>.+)",
               r"(?P<text>.+?) dabao"),
              (),
              help_text="click [on] [the] <text> | <text> par click karo | <text> dabao"),
    IntentDef("type_text", "type_text",
              (r"(?:type karo|likho) (?P<text>.+)",
               r"type (?P<text>.+)"),
              (),
              help_text="type <text> | likho <text>"),
    IntentDef("open_app", "open_app",
              (r"(?:open|launch|start) app (?P<name>.+)",
               r"app (?P<name>.+?) kholo"),
              (),
              help_text="open app <name> | app <name> kholo"),
    IntentDef("open_folder", "open_folder",
              (r"(?:open|show) folder (?P<name>.+)",
               r"folder (?P<name>.+?) kholo"),
              (),
              help_text="open folder <name> | folder <name> kholo"),
    IntentDef("site_search", "search",
              (r"(?P<engine>google|youtube) (?:pe|par|on) (?:search karo|khojo|dhundo|dikhao|batao) (?P<query>.+)",
               r"(?P<engine>google|youtube) (?:pe|par|on) (?P<query>.+?) (?:search karo|khojo|dhundo|dikhao|batao|chalao)",
               r"(?:search|find|dikhao|batao) (?P<query>.+?) (?:on|pe|par) (?P<engine>google|youtube)",
               r"search (?P<engine>google|youtube) for (?P<query>.+)"),
              (),
              help_text="google pe <query> batao | <query> on youtube"),
    IntentDef("search_in_page", "search_in_page",
              (r"(?:search|find) (?P<query>.+?) (?:here|on this page|in this page)",
               r"yahan (?P<query>.+?) (?:search karo|khojo|dhundo)"),
              (),
              help_text="search <query> here | yahan <query> search karo"),
    IntentDef("open_channel", "open_channel",
              (r"(?:open|go to|show|visit) (?:the |that |this )?channel",
               r"(?:wo|vo|ye) channel(?: kholo| chalao)?",
               r"(?:open|go to|show|visit) (?P<name>.+?) channel(?: kholo| chalao)?",
               r"(?:youtube (?:pe|par|on) )?(?P<name>.+?)(?: ka)? channel (?:kholo|chalao|open karo)",
               r"(?:open|show) channel (?P<name>.+)"),
              (),
              {"name": "__CONTEXT__"},
              "open <name> channel | open that channel | <name> channel kholo"),
    IntentDef("play_media", "play_media",
              (r"(?:play|watch|listen to) (?P<query>.+)",
               r"(?P<query>.+?) (?:bajao|sunao|song chalao|video chalao)"),
              (),
              help_text="play <song/video> | watch <topic> | <song> sunao"),
    IntentDef("answer_question", "answer_question",
              (r"(?:what is|what's|who is|who's|where is|when was|when is|why is|how to|how do i|how does|define|explain|tell me about) (?P<query>.+)",
               r"(?P<query>.+?) (?:kya hai|kya hota hai|kaun hai|kaise kare|kaise karte hain|ke bare mein batao|ke baare me batao)"),
              (),
              help_text="what is <topic> | how to <task> | <topic> kya hai"),
    # Greedy intents LAST:
    IntentDef("open_site", "open_site",
              (r"(?:kholo|open karo) (?P<site>.+)",
               r"(?:open|go to|launch|visit|navigate to) (?:the )?(?P<site>.+)",
               r"(?P<site>.+?) (?:kholo|chalao|open karo)"),
              (),
              help_text="open | go to <site|domain> | <site> kholo | <site> chalao"),
    IntentDef("search", "search",
              (r"(?:search (?:the web )?for|look up|find|google) (?P<query>.+)",
               r"(?:search karo|khojo|dhundo|google karo|batao|dikhao) (?P<query>.+)",
               r"(?P<query>.+?) (?:search karo|khojo|dhundo|google karo|batao|dikhao)"),
              (),
              help_text="search for | google | khojo | dhundo <query>"),
)


# =============================================================================
# 2. EXCEPTION HIERARCHY
# =============================================================================
class VoiceAgentError(Exception):
    """Base class for all expected agent errors."""


class ConfigError(VoiceAgentError):
    """Invalid configuration or environment."""


class AudioError(VoiceAgentError):
    """Audio subsystem error."""


class AudioDeviceError(AudioError):
    """Microphone cannot be opened or stopped unexpectedly."""


class SpeechError(VoiceAgentError):
    """Speech recognition error."""


class ActionError(VoiceAgentError):
    """A command could not be validated or executed."""


class BrowserError(VoiceAgentError):
    """Browser operation error."""


class BrowserCrashedError(BrowserError):
    """Browser window closed, crashed, or disconnected."""


class ElementNotFound(BrowserError):
    """No matching interactive element found on page."""


# =============================================================================
# 3. LOGGING & EVENT BUS
# =============================================================================
class _OneLineFormatter(logging.Formatter):
    """Console formatter that omits stack traces (full tracebacks stay in agent.log)."""

    def format(self, record: logging.LogRecord) -> str:
        saved = (record.exc_info, record.exc_text)
        record.exc_info, record.exc_text = None, None
        try:
            return super().format(record)
        finally:
            record.exc_info, record.exc_text = saved


def setup_logging(cfg: LoggingConfig, level_name: str) -> logging.Logger:
    """Configure rotating file logger (5 MB x 5) and console logger."""
    logger = logging.getLogger("voice_agent")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    level = getattr(logging, level_name.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    try:
        fh = logging.handlers.RotatingFileHandler(
            cfg.log_dir / cfg.filename, maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count, encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot open log file in {cfg.log_dir}: {exc}") from exc
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-8s [%(threadName)s] %(name)s: %(message)s"))
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level if level < logging.INFO else max(level, logging.WARNING))
    console.setFormatter(_OneLineFormatter("%(levelname)s: %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(console)
    return logger


def install_excepthooks(logger: logging.Logger, cfg: LoggingConfig) -> None:
    """Log uncaught exceptions from main and worker threads."""
    log_path = cfg.log_dir / cfg.filename

    def _sys_hook(exc_type: type, exc: BaseException, tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        say_error(f"Unexpected {exc_type.__name__}: {exc} (details: {log_path})")

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread else "unknown"
        logger.critical("Uncaught exception in thread %s", name,
                        exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


class AgentState(str, Enum):
    """Agent lifecycle state machine."""
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    ACTING = "acting"
    SPEAKING = "speaking"
    PAUSED = "paused"


class EventBus:
    """Thread-safe pub/sub event bus with persistent JSONL logging to data/logs/events.jsonl."""

    def __init__(self, events_path: Optional[Path], logger: logging.Logger) -> None:
        self._path = events_path
        self._log = logger
        self._lock = threading.Lock()
        self._subs: dict[str, list[Callable[[str, dict[str, Any]], None]]] = {}
        self._fh: Any = None
        if events_path is not None:
            try:
                events_path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = events_path.open("a", encoding="utf-8")
            except OSError as exc:
                self._log.debug("Failed opening event log: %s", exc)
        self.state = AgentState.IDLE

    def close(self) -> None:
        """Close the underlying JSONL log file handle cleanly."""
        with self._lock:
            fh, self._fh = self._fh, None
        if fh is not None:
            try:
                fh.flush()
                fh.close()
            except OSError:
                pass

    def subscribe(self, event_type: str, cb: Callable[[str, dict[str, Any]], None]) -> None:
        """Subscribe a listener to a named event type or '*' for all events."""
        with self._lock:
            self._subs.setdefault(event_type, []).append(cb)

    def set_state(self, new_state: AgentState) -> None:
        """Transition state and emit a state_change event."""
        with self._lock:
            old = self.state
            self.state = new_state
        if old != new_state:
            self.emit("state_change", {"from": old.value, "to": new_state.value})

    def emit(self, event_type: str, payload: Optional[dict[str, Any]] = None) -> None:
        """Publish an event to subscribers and append to events.jsonl."""
        data = dict(payload or {})
        record = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
            "event": event_type,
            "state": self.state.value,
            "data": data,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.write(line)
                    self._fh.flush()
                except OSError as exc:
                    self._log.debug("Failed writing event log: %s", exc)
            listeners = list(self._subs.get(event_type, ())) + list(self._subs.get("*", ()))
        for cb in listeners:
            try:
                cb(event_type, data)
            except Exception as exc:
                self._log.debug("Event listener error for %s: %s", event_type, exc)


# =============================================================================
# 4. PERSONALIZATION PROFILE (data/profile.json, hot-reloaded)
# =============================================================================
@dataclass(frozen=True)
class UserProfile:
    """User preferences, macros, correction memory, and safety allowlists."""
    user_name: str = ""
    preferred_language: str = "auto"  # auto | en | hi
    assistant_name: str = "Batu"
    favorite_sites: Mapping[str, str] = field(default_factory=lambda: {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "github": "https://github.com",
        "gmail": "https://mail.google.com",
        "wikipedia": "https://www.wikipedia.org",
        "reddit": "https://www.reddit.com",
        "stack overflow": "https://stackoverflow.com",
        "linkedin": "https://www.linkedin.com",
    })
    aliases: Mapping[str, str] = field(default_factory=lambda: {
        "you tube": "youtube", "you do": "youtube", "you too": "youtube",
        "u tube": "youtube", "utube": "youtube", "gogle": "google",
        "git hub": "github", "g mail": "gmail", "wiki": "wikipedia",
        "stackoverflow": "stack overflow", "linked in": "linkedin",
    })
    custom_search_engine: str = "https://duckduckgo.com/?q={query}"
    tts_voice: str = ""
    allowed_apps: Mapping[str, str] = field(default_factory=lambda: {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
    })
    allowed_folders: tuple[str, ...] = (str(BASE_DIR), str(SCREENSHOTS_DIR))
    macros: Mapping[str, str] = field(default_factory=dict)
    corrections: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return {
            "user_name": self.user_name,
            "preferred_language": self.preferred_language,
            "assistant_name": self.assistant_name,
            "favorite_sites": dict(self.favorite_sites),
            "aliases": dict(self.aliases),
            "custom_search_engine": self.custom_search_engine,
            "tts_voice": self.tts_voice,
            "allowed_apps": dict(self.allowed_apps),
            "allowed_folders": list(self.allowed_folders),
            "macros": dict(self.macros),
            "corrections": dict(self.corrections),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "UserProfile":
        """Load profile safely with defaults for missing keys."""
        defaults = cls()
        lang = str(raw.get("preferred_language", defaults.preferred_language)).lower()
        if lang not in ("auto", "en", "hi"):
            lang = "auto"
        return cls(
            user_name=str(raw.get("user_name", defaults.user_name)),
            preferred_language=lang,
            assistant_name=str(raw.get("assistant_name", defaults.assistant_name)) or "Batu",
            favorite_sites={str(k).lower(): str(v) for k, v in dict(raw.get("favorite_sites", defaults.favorite_sites)).items()},
            aliases={str(k).lower(): str(v).lower() for k, v in dict(raw.get("aliases", defaults.aliases)).items()},
            custom_search_engine=str(raw.get("custom_search_engine", defaults.custom_search_engine)),
            tts_voice=str(raw.get("tts_voice", defaults.tts_voice)),
            allowed_apps={str(k).lower(): str(v) for k, v in dict(raw.get("allowed_apps", defaults.allowed_apps)).items()},
            allowed_folders=tuple(str(x) for x in raw.get("allowed_folders", defaults.allowed_folders)),
            macros={str(k).lower(): str(v) for k, v in dict(raw.get("macros", defaults.macros)).items()},
            corrections={str(k).lower(): str(v) for k, v in dict(raw.get("corrections", defaults.corrections)).items()},
        )


class ProfileStore:
    """Loads, auto-creates, hot-reloads, and persists data/profile.json."""

    def __init__(self, path: Optional[Path], logger: logging.Logger) -> None:
        self._path = path
        self._log = logger
        self._lock = threading.RLock()
        self._mtime_ns: int = -1
        self._profile = UserProfile()
        if path is not None:
            self._init_or_load()

    def _init_or_load(self) -> None:
        assert self._path is not None
        if not self._path.exists():
            self._save_locked(self._profile)
            return
        self._reload_locked()

    def _reload_locked(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            st = self._path.stat()
            if st.st_mtime_ns == self._mtime_ns:
                return
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                self._profile = UserProfile.from_dict(data)
            self._mtime_ns = st.st_mtime_ns
        except (OSError, ValueError, TypeError) as exc:
            self._log.warning("Could not reload %s (%s); keeping previous profile.", self._path, exc)

    def _save_locked(self, profile: UserProfile) -> None:
        self._profile = profile
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self._path)
            self._mtime_ns = self._path.stat().st_mtime_ns
        except OSError as exc:
            self._log.warning("Could not save profile %s: %s", self._path, exc)

    def get(self) -> UserProfile:
        """Return current profile (hot-reloading if edited on disk)."""
        with self._lock:
            self._reload_locked()
            return self._profile

    def add_macro(self, trigger: str, command: str) -> None:
        """Persist a custom voice macro."""
        with self._lock:
            self._reload_locked()
            macros = dict(self._profile.macros)
            macros[trigger.strip().lower()] = command.strip()
            self._save_locked(replace(self._profile, macros=macros))

    def add_correction(self, heard: str, intended: str) -> None:
        """Persist a heard -> intended voice correction."""
        with self._lock:
            self._reload_locked()
            corrections = dict(self._profile.corrections)
            corrections[heard.strip().lower()] = intended.strip()
            self._save_locked(replace(self._profile, corrections=corrections))


# =============================================================================
# 5. AUDIO CAPTURE, CALIBRATION & ANTI-ALIASING RESAMPLER
# =============================================================================
def _lowpass_kernel(src_rate: int, dst_rate: int, np_mod: Any, taps: int = 21) -> Any:
    """Build a Hann-windowed sinc FIR low-pass kernel for downsampling."""
    cutoff = min(0.49, 0.45 * dst_rate / max(src_rate, 1))
    n = np_mod.arange(taps, dtype=np_mod.float32) - (taps - 1) / 2.0
    h = np_mod.sinc(2.0 * cutoff * n) * np_mod.hanning(taps).astype(np_mod.float32)
    h = h / np_mod.sum(h)
    return h.astype(np_mod.float32)


class StreamResampler:
    """Stateful block-wise anti-aliased mono resampler (eliminates block boundary clicks)."""

    def __init__(self, src_rate: int, dst_rate: int, np_mod: Any) -> None:
        self._src = src_rate
        self._dst = dst_rate
        self._np = np_mod
        self._kernel = _lowpass_kernel(src_rate, dst_rate, np_mod) if src_rate > dst_rate else None
        self._tail = np_mod.zeros(len(self._kernel) - 1, dtype=np_mod.float32) if self._kernel is not None else None

    def process(self, samples: Any) -> Any:
        """Resample 1D int16/float32 array to dst_rate with anti-aliasing."""
        np = self._np
        if samples.size == 0 or self._src == self._dst:
            return samples.astype(np.int16)
        x = samples.astype(np.float32)
        if self._kernel is not None and self._tail is not None:
            k_len = len(self._kernel) - 1
            padded = np.concatenate([self._tail, x])
            self._tail = x[-k_len:].copy() if x.size >= k_len else padded[-k_len:].copy()
            filtered = np.convolve(padded, self._kernel, mode="valid")
            # Compensate group delay by trimming k_len//2 from start if aligned, else use valid length
            x = filtered
        n_in = x.size
        n_out = max(1, int(round(samples.size * self._dst / self._src)))
        step = (n_in - 1) / max(n_out - 1, 1) if n_in > 1 else 0.0
        pos = np.arange(n_out, dtype=np.float32) * step
        idx = np.arange(n_in, dtype=np.float32)
        resampled = np.interp(pos, idx, x)
        return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def resample_pcm16(samples: Any, src_rate: int, dst_rate: int, np_mod: Any) -> Any:
    """Resample 1D int16/float32 mono audio to dst_rate using anti-aliased interpolation."""
    return StreamResampler(src_rate, dst_rate, np_mod).process(samples)


def normalize_utterance_pcm(pcm_16k: bytes, np_mod: Any, min_rms: float = 35.0,
                            target_rms: float = 3600.0, max_gain: float = 10.0) -> tuple[bytes, float, int]:
    """DC-center and level-normalize an utterance for optimal STT accuracy (no clipping)."""
    arr = np_mod.frombuffer(pcm_16k, dtype=np_mod.int16).astype(np_mod.float32)
    if arr.size == 0:
        return pcm_16k, 0.0, 0
    arr = arr - float(np_mod.mean(arr))
    rms = float(np_mod.sqrt(np_mod.mean(np_mod.square(arr))))
    peak = int(np_mod.max(np_mod.abs(arr)))
    if rms < min_rms or peak < 120:
        return pcm_16k, rms, peak
    gain = min(max_gain, target_rms / max(rms, 1.0), 28000.0 / max(peak, 1))
    if gain > 1.08:
        scaled = np_mod.clip(np_mod.rint(arr * gain), -32768, 32767).astype(np_mod.int16)
        return scaled.tobytes(), rms * gain, int(round(peak * gain))
    return pcm_16k, rms, peak


def format_level_meter(rms: float, peak: int, width: int = 24) -> str:
    """Render a compact console VU bar for calibration and diagnostics."""
    norm = min(1.0, rms / 6000.0)
    filled = int(round(norm * width))
    bar = "#" * filled + "-" * (width - filled)
    clip = " CLIP!" if peak >= 32000 else ""
    return f"[{bar}] rms={rms:6.1f} peak={peak:5d}{clip}"


@dataclass(frozen=True)
class CalibrationResult:
    """Result of ambient microphone calibration."""
    noise_floor: float
    peak: int
    gain: float
    too_quiet: bool
    clipping: bool
    summary: str


class AudioCapture:
    """Non-blocking microphone stream with automatic sample-rate resampling and calibration."""

    def __init__(self, cfg: AudioConfig, logger: logging.Logger) -> None:
        self._cfg = cfg
        self._log = logger
        self._queue: "queue.Queue[bytes]" = queue.Queue(maxsize=cfg.queue_blocks)
        self._stream: Any = None
        self._finished = threading.Event()
        self._status = ""
        self._dropped = 0
        self.device_name = "unknown"
        self.device_rate = cfg.sample_rate
        self.device_channels = cfg.channels
        self.gain = 1.0
        self.noise_floor = 120.0
        self._np: Any = None
        self._resampler: Optional[StreamResampler] = None
        self._frame_buf = bytearray()

    def open(self) -> None:
        """Open input stream at 16 kHz or fallback to device default rate with resampling."""
        self._finished.clear()
        self._status = ""
        self._dropped = 0
        self._frame_buf.clear()
        self.flush()
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            pkg = "numpy" if "numpy" in str(exc) else "sounddevice"
            raise ConfigError(f"Missing package '{pkg}'. Install with: pip install {pkg}") from exc
        self._np = np
        try:
            info = sd.query_devices(self._cfg.device, "input")
            self.device_name = str(info.get("name", "unknown"))
            default_sr = int(round(float(info.get("default_samplerate", self._cfg.sample_rate))))
            max_ch = max(1, int(info.get("max_input_channels", 1)))
        except Exception as exc:
            self._log.debug("Device query failed: %s", exc)
            default_sr = self._cfg.sample_rate
            max_ch = 1

        chosen_rate = self._cfg.sample_rate
        chosen_ch = 1
        for rate in (self._cfg.sample_rate, default_sr):
            for ch in (1, min(2, max_ch)):
                try:
                    sd.check_input_settings(device=self._cfg.device, samplerate=rate,
                                            channels=ch, dtype="int16")
                    chosen_rate, chosen_ch = rate, ch
                    break
                except Exception:
                    continue
            else:
                continue
            break

        self.device_rate = chosen_rate
        self.device_channels = chosen_ch
        self._resampler = (StreamResampler(chosen_rate, self._cfg.sample_rate, np)
                           if chosen_rate != self._cfg.sample_rate else None)
        blocksize = max(1, int(round(chosen_rate * self._cfg.frame_samples / self._cfg.sample_rate)))
        try:
            self._stream = sd.RawInputStream(
                samplerate=chosen_rate, blocksize=blocksize, device=self._cfg.device,
                channels=chosen_ch, dtype="int16",
                callback=self._callback, finished_callback=self._finished.set)
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise AudioDeviceError(f"Cannot open microphone '{self.device_name}': {exc}") from exc
        self._log.info("Microphone opened: %s (%d Hz -> %d Hz, ch=%d)",
                       self.device_name, chosen_rate, self._cfg.sample_rate, chosen_ch)

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """PortAudio callback: drop-oldest if full so audio thread never blocks."""
        if status:
            self._status = str(status)
        raw = bytes(indata)
        try:
            self._queue.put_nowait(raw)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(raw)
            except queue.Full:
                pass
            self._dropped += 1

    def _to_16k_mono(self, raw: bytes) -> Any:
        np = self._np
        arr = np.frombuffer(raw, dtype=np.int16)
        if arr.size == 0:
            return arr
        if self.device_channels > 1:
            usable = (arr.size // self.device_channels) * self.device_channels
            arr = arr[:usable].reshape(-1, self.device_channels).mean(axis=1)
        if self._resampler is not None:
            return self._resampler.process(arr)
        return arr.astype(np.int16)

    def _check_alive(self) -> None:
        try:
            active = bool(self._stream is not None and not self._finished.is_set()
                          and self._stream.active)
        except Exception as exc:
            raise AudioDeviceError(f"Microphone stream error: {exc}") from exc
        if not active:
            raise AudioDeviceError("The microphone stream stopped unexpectedly.")

    def calibrate(self, stop_event: threading.Event, show_meter: bool = True) -> CalibrationResult:
        """Measure 1.5 s ambient noise floor, set safe auto-gain, warn if quiet/clipping."""
        np = self._np
        deadline = time.monotonic() + self._cfg.calibration_s
        rms_values: list[float] = []
        max_peak = 0
        is_tty = show_meter and sys.stdout.isatty()
        while not stop_event.is_set() and time.monotonic() < deadline:
            try:
                raw = self._queue.get(timeout=0.1)
            except queue.Empty:
                self._check_alive()
                continue
            samples = self._to_16k_mono(raw)
            if samples.size == 0:
                continue
            sf = samples.astype(np.float32) - float(np.mean(samples))
            rms = float(np.sqrt(np.mean(np.square(sf))))
            peak = int(np.max(np.abs(samples)))
            rms_values.append(rms)
            max_peak = max(max_peak, peak)
            if is_tty:
                with _PRINT_LOCK:
                    print(f"\rCalibrating mic {format_level_meter(rms, peak)}", end="", flush=True)
        if is_tty:
            with _PRINT_LOCK:
                print("\r\033[2K", end="", flush=True)
        noise = float(np.median(rms_values)) if rms_values else 100.0
        self.noise_floor = max(40.0, noise)
        too_quiet = max_peak == 0 or (noise < self._cfg.quiet_warn_rms and max_peak < 3)
        clipping = max_peak >= self._cfg.clip_warn_peak
        if max_peak > 0 and noise < 350.0 and not clipping:
            self.gain = min(self._cfg.max_auto_gain, max(1.0, 700.0 / max(noise * 2.0, 22.0)))
        else:
            self.gain = 1.0
        parts = [f"noise_floor={self.noise_floor:.1f}", f"peak={max_peak}", f"gain={self.gain:.2f}x"]
        if too_quiet:
            parts.append("WARNING: mic appears muted or zero signal")
        if clipping:
            parts.append("WARNING: mic clipping")
        summary = ", ".join(parts)
        self._log.info("Calibration: %s", summary)
        return CalibrationResult(self.noise_floor, max_peak, self.gain, too_quiet, clipping, summary)

    def adapt_speech_gain(self, post_rms: float, post_peak: int) -> None:
        """Gently adapt mic preamp gain from live speech loudness without clipping."""
        if post_rms <= 0.0:
            return
        if post_peak >= 30500:
            self.gain = max(1.0, self.gain * 0.85)
        elif post_rms < 1400.0 and post_peak < 16000:
            self.gain = min(self._cfg.max_auto_gain, max(1.0, self.gain * 1.25))

    def blocks(self, stop_event: threading.Event) -> Iterator[bytes]:
        """Yield exact 512-sample (32 ms) 16 kHz mono int16 PCM frames."""
        if self._stream is None:
            raise AudioDeviceError("Microphone is not open.")
        np = self._np
        frame_bytes = self._cfg.frame_samples * 2
        is_tty = self._cfg.live_meter and sys.stdout.isatty()
        last_meter = 0.0
        while not stop_event.is_set():
            try:
                raw = self._queue.get(timeout=0.25)
            except queue.Empty:
                self._check_alive()
                continue
            if self._status:
                self._log.warning("Audio status: %s", self._status)
                self._status = ""
            mono = self._to_16k_mono(raw)
            if mono.size == 0:
                continue
            peak = int(np.max(np.abs(mono)))
            if self.gain > 1.01 and peak > 0:
                # Peak-safe auto-gain prevents clipping when user speaks closely
                eff_gain = min(self.gain, 28000.0 / peak)
                scaled = (np.clip(np.rint(mono.astype(np.float32) * eff_gain),
                                  -32768, 32767).astype(np.int16)
                          if eff_gain > 1.01 else mono)
            else:
                scaled = mono
            if is_tty:
                now = time.monotonic()
                if now - last_meter >= 0.25:
                    last_meter = now
                    sf = scaled.astype(np.float32) - float(np.mean(scaled))
                    rms = float(np.sqrt(np.mean(np.square(sf))))
                    s_peak = int(np.max(np.abs(scaled)))
                    with _PRINT_LOCK:
                        print(f"\rMic {format_level_meter(rms, s_peak)}", end="", flush=True)
            self._frame_buf.extend(scaled.tobytes())
            while len(self._frame_buf) >= frame_bytes:
                yield bytes(self._frame_buf[:frame_bytes])
                del self._frame_buf[:frame_bytes]

    def flush(self) -> None:
        """Discard queued audio."""
        self._frame_buf.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        """Stop and close stream."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception as exc:
            self._log.debug("Microphone close error: %s", exc)
        if self._dropped:
            self._log.info("Dropped %d audio blocks (queue overflow)", self._dropped)


# =============================================================================
# 6. VAD SEGMENTER & SPEECH RECOGNIZERS
# =============================================================================
def _find_silero_onnx() -> Optional[Path]:
    """Locate silero_vad_v6.onnx bundled with faster-whisper or in data/models/."""
    local = MODELS_DIR / "silero_vad_v6.onnx"
    if local.is_file():
        return local
    try:
        from faster_whisper.utils import get_assets_path
        assets = Path(get_assets_path())
        for name in ("silero_vad_v6.onnx", "silero_vad.onnx"):
            candidate = assets / name
            if candidate.is_file():
                return candidate
    except ImportError:
        pass
    return None


class FrameVAD(ABC):
    """Per-frame speech/silence detector."""

    name: str = "base"

    @abstractmethod
    def is_speech(self, pcm_frame: bytes) -> tuple[bool, float]:
        """Return (is_voiced, probability_or_score)."""

    def reset(self) -> None:
        """Reset internal state."""


class SileroFrameVAD(FrameVAD):
    """Streaming Silero VAD v6 via onnxruntime with SNR energy assist (no torch required)."""

    name = "silero"

    def __init__(self, onnx_path: Path, threshold: float, neg_threshold: float,
                 initial_noise: float = 120.0) -> None:
        import numpy as np
        import onnxruntime as ort
        self._np = np
        self._th = threshold
        self._neg = neg_threshold
        self._bg_rms = max(40.0, initial_noise)
        self._active = False
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4
        self._sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"],
                                          sess_options=opts)
        self.reset()

    def reset(self) -> None:
        np = self._np
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)
        self._active = False

    def is_speech(self, pcm_frame: bytes) -> tuple[bool, float]:
        np = self._np
        raw_s = np.frombuffer(pcm_frame, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(raw_s - float(np.mean(raw_s)))))) if raw_s.size else 0.0
        wav = raw_s / 32768.0
        if wav.size != 512:
            if wav.size < 512:
                wav = np.pad(wav, (0, 512 - wav.size))
            else:
                wav = wav[:512]
        x = np.concatenate([self._ctx, wav.reshape(1, 512)], axis=1)
        self._ctx = wav[-64:].reshape(1, 64).copy()
        out, self._h, self._c = self._sess.run(None, {"input": x, "h": self._h, "c": self._c})
        prob = float(out.squeeze())
        if prob < 0.12:
            self._bg_rms = min(2000.0, 0.96 * self._bg_rms + 0.04 * rms)
        speech_hit = (prob >= self._th) or (prob >= 0.12 and rms >= max(240.0, self._bg_rms * 3.5))
        speech_drop = (prob < self._neg) and (rms < max(160.0, self._bg_rms * 2.0))
        if self._active:
            if speech_drop:
                self._active = False
        elif speech_hit:
            self._active = True
        return self._active, prob


class WebRTCFrameVAD(FrameVAD):
    """Streaming webrtcvad wrapper (buffers 32 ms frames into 30 ms chunks)."""

    name = "webrtcvad"

    def __init__(self, mode: int = 2, sample_rate: int = 16000) -> None:
        import webrtcvad
        self._vad = webrtcvad.Vad(mode)
        self._sr = sample_rate
        self._buf = bytearray()

    def reset(self) -> None:
        self._buf.clear()

    def is_speech(self, pcm_frame: bytes) -> tuple[bool, float]:
        self._buf.extend(pcm_frame)
        chunk_bytes = (self._sr * 30 // 1000) * 2
        hits, total = 0, 0
        while len(self._buf) >= chunk_bytes:
            chunk = bytes(self._buf[:chunk_bytes])
            del self._buf[:chunk_bytes]
            total += 1
            if self._vad.is_speech(chunk, self._sr):
                hits += 1
        voiced = hits > 0 if total else False
        return voiced, 1.0 if voiced else 0.0


class AdaptiveRMSVAD(FrameVAD):
    """Fallback adaptive VAD with DC removal and continuous noise tracking."""

    name = "adaptive"

    def __init__(self, initial_noise: float = 120.0) -> None:
        import numpy as np
        self._np = np
        self._noise = max(50.0, initial_noise)
        self._in_speech = False

    def reset(self) -> None:
        self._in_speech = False

    def is_speech(self, pcm_frame: bytes) -> tuple[bool, float]:
        np = self._np
        s = np.frombuffer(pcm_frame, dtype=np.int16).astype(np.float32)
        if s.size == 0:
            return False, 0.0
        s = s - float(np.mean(s))
        rms = float(np.sqrt(np.mean(np.square(s))))
        start_th = max(220.0, self._noise * 2.6)
        stop_th = max(160.0, self._noise * 1.7)
        if not self._in_speech:
            if rms >= start_th:
                self._in_speech = True
                return True, min(1.0, rms / 2000.0)
            self._noise = min(2500.0, 0.96 * self._noise + 0.04 * rms)
            return False, min(0.4, rms / max(start_th, 1.0))
        if rms >= stop_th:
            return True, min(1.0, rms / 2000.0)
        self._in_speech = False
        return False, min(0.4, rms / max(start_th, 1.0))


def build_frame_vad(cfg: VADConfig, noise_floor: float, logger: logging.Logger) -> FrameVAD:
    """Create the best available VAD (Silero ONNX -> webrtcvad -> adaptive RMS)."""
    if cfg.backend in ("auto", "silero"):
        onnx_path = _find_silero_onnx()
        if onnx_path is not None and importlib.util.find_spec("onnxruntime") is not None:
            try:
                return SileroFrameVAD(onnx_path, cfg.silero_threshold, cfg.silero_neg_threshold, noise_floor)
            except Exception as exc:
                logger.warning("Silero VAD init failed (%s); falling back.", exc)
    if cfg.backend in ("auto", "webrtcvad") and importlib.util.find_spec("webrtcvad") is not None:
        try:
            return WebRTCFrameVAD(cfg.webrtcvad_mode)
        except Exception as exc:
            logger.warning("WebRTC VAD init failed (%s); falling back.", exc)
    return AdaptiveRMSVAD(noise_floor)


@dataclass(frozen=True)
class SpeechUtterance:
    """One segmented speech utterance ready for STT."""
    pcm_16k: bytes
    duration_ms: float
    peak: int
    vad_score: float


class SpeechSegmenter:
    """Segments continuous 32 ms PCM frames into utterances using FrameVAD."""

    def __init__(self, vad: FrameVAD, cfg: VADConfig, sample_rate: int = 16000) -> None:
        self._vad = vad
        self._cfg = cfg
        self._sr = sample_rate
        self._frame_ms = 32.0
        self._preroll: deque[bytes] = deque(maxlen=max(1, int(round(cfg.preroll_ms / self._frame_ms))))
        self._tail_frames = max(2, int(round(cfg.trailing_silence_ms / self._frame_ms)))
        self._buf: list[bytes] = []
        self._last_voiced_len = 0
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._max_prob = 0.0

    def reset(self) -> None:
        """Clear partial utterance state."""
        self._buf = []
        self._last_voiced_len = 0
        self._preroll.clear()
        self._in_speech = False
        self._speech_ms = self._silence_ms = self._total_ms = self._max_prob = 0.0
        self._vad.reset()

    def accept_frame(self, pcm_frame: bytes) -> Optional[SpeechUtterance]:
        """Consume one 32 ms frame; return SpeechUtterance at utterance end or None."""
        voiced, prob = self._vad.is_speech(pcm_frame)
        self._max_prob = max(self._max_prob, prob)
        if not self._in_speech:
            if not voiced:
                self._preroll.append(pcm_frame)
                return None
            self._in_speech = True
            self._buf = list(self._preroll) + [pcm_frame]
            self._last_voiced_len = len(self._buf)
            self._preroll.clear()
            self._speech_ms = self._frame_ms
            self._silence_ms = 0.0
            self._total_ms = len(self._buf) * self._frame_ms
            return None

        self._buf.append(pcm_frame)
        self._total_ms += self._frame_ms
        if voiced:
            self._speech_ms += self._frame_ms
            self._silence_ms = 0.0
            self._last_voiced_len = len(self._buf)
        else:
            self._silence_ms += self._frame_ms

        if (self._silence_ms >= self._cfg.silence_ms
                or self._total_ms >= self._cfg.max_utterance_s * 1000.0):
            return self._emit()
        return None

    def _emit(self) -> Optional[SpeechUtterance]:
        keep = min(len(self._buf), self._last_voiced_len + self._tail_frames)
        buf, speech_ms, score = self._buf[:keep], self._speech_ms, self._max_prob
        self.reset()
        if speech_ms < self._cfg.min_speech_ms or not buf:
            return None
        pcm = b"".join(buf)
        samples = array.array("h")
        samples.frombytes(pcm)
        peak = max(abs(min(samples)), abs(max(samples))) if samples else 0
        return SpeechUtterance(pcm, len(buf) * self._frame_ms, peak, score)


@dataclass(frozen=True)
class TranscriptResult:
    """STT output with language, confidence, N-best alternatives, and debug metadata."""
    text: str
    language: str
    confidence: float
    filtered_reason: str = ""
    alternatives: tuple[str, ...] = ()


_HALLUCINATION_EXACT = frozenset({
    "thanks for watching", "thank you for watching", "thank you very much for watching",
    "thanks for listening", "please subscribe", "like and subscribe",
    "subscribe to my channel", "see you next time", "subtitles by", "amara.org",
    "you", "bye", "thank you", "silence",
})
_REPEAT_LOOP_RE = re.compile(r"\b(\w+(?:\s+\w+){0,2})\b(?:\s+\1){3,}", re.IGNORECASE)


def is_hallucination(text: str, segments: Sequence[Any], cfg: STTConfig) -> str:
    """Return a non-empty reason if Whisper output looks like a hallucination."""
    cleaned = re.sub(r"[^\w\s\u0900-\u097F]", "", text.lower()).strip()
    if not cleaned:
        return "empty"
    if cleaned in _HALLUCINATION_EXACT:
        return f"phrase:{cleaned}"
    if _REPEAT_LOOP_RE.search(cleaned):
        return "repeat_loop"
    words = cleaned.split()
    if len(words) >= 8 and len(set(words)) <= 2:
        return "low_diversity"
    for seg in segments:
        if getattr(seg, "compression_ratio", 0.0) > cfg.max_compression_ratio:
            return "compression_ratio"
        if getattr(seg, "avg_logprob", 0.0) < cfg.min_avg_logprob:
            return "avg_logprob"
        if getattr(seg, "no_speech_prob", 0.0) > cfg.max_no_speech_prob:
            return "no_speech_prob"
    return ""


@dataclass(frozen=True)
class STTSelection:
    """Chosen STT backend and local model directory or remote model identifier."""
    engine: str
    model_dir: Path
    model_name: str = ""


def _whisper_rank(path: Path) -> int:
    name = path.name.lower()
    if name.endswith(".en"):
        return -1
    for rank, tag in enumerate(("large-v3-turbo", "large-v3", "large", "medium", "small", "base", "tiny")):
        if tag in name:
            return rank
    return 10


def _has_cuda() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _cpu_rank(path: Path) -> int:
    """CPU order: small, base, tiny, then heavier models."""
    name = path.name.lower()
    for rank, tag in enumerate(("small", "base", "tiny", "medium", "large-v3-turbo", "large")):
        if tag in name:
            return rank
    return 10


def resolve_stt(stt: STTConfig, language: str = "auto",
                has_groq_key: bool = False, groq_model: str = "whisper-large-v3-turbo") -> Optional[STTSelection]:
    """Select STT backend: local Whisper/Vosk (offline) or optional Groq Whisper (zero local RAM)."""
    candidates = [d for d in stt.whisper_model_dirs if (d / "model.bin").is_file() and not d.name.lower().endswith(".en")]
    if MODELS_DIR.is_dir():
        for d in MODELS_DIR.iterdir():
            if d.is_dir() and d not in candidates and (d / "model.bin").is_file() and not d.name.lower().endswith(".en"):
                candidates.append(d)
    candidates.sort(key=_whisper_rank if _has_cuda() else _cpu_rank)
    whisper_dir = candidates[0] if candidates else None
    vosk_dir = next((d for d in stt.vosk_model_dirs if (d / "am").is_dir()), None)
    if stt.engine == "whisper":
        return STTSelection("whisper", whisper_dir, whisper_dir.name) if whisper_dir else None
    if stt.engine == "vosk":
        if language == "hi":
            return None
        return STTSelection("vosk", vosk_dir, vosk_dir.name) if vosk_dir else None
    if stt.engine == "groq":
        return STTSelection("groq", MODELS_DIR / groq_model, groq_model) if has_groq_key else None
    if whisper_dir and importlib.util.find_spec("faster_whisper") and importlib.util.find_spec("numpy"):
        return STTSelection("whisper", whisper_dir, whisper_dir.name)
    if language != "hi" and vosk_dir and importlib.util.find_spec("vosk"):
        return STTSelection("vosk", vosk_dir, vosk_dir.name)
    if whisper_dir:
        return STTSelection("whisper", whisper_dir, whisper_dir.name)
    if language != "hi" and vosk_dir:
        return STTSelection("vosk", vosk_dir, vosk_dir.name)
    if has_groq_key:
        return STTSelection("groq", MODELS_DIR / groq_model, groq_model)
    return None


class SpeechRecognizer(ABC):
    """Transcribes one speech utterance into text + language + confidence."""

    @abstractmethod
    def transcribe(self, pcm_16k: bytes, language_pref: str,
                   prompt: str = "", hotwords: str = "") -> TranscriptResult:
        """Transcribe 16 kHz int16 mono PCM."""


class WhisperSTT(SpeechRecognizer):
    """Multilingual faster-whisper (GPU float16 if CUDA else CPU int8) with {en, hi} gating."""

    def __init__(self, model_dir: Path, cfg: STTConfig, logger: logging.Logger) -> None:
        try:
            import ctranslate2
            import numpy as np
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ConfigError(f"Missing STT package: {exc}. Install with: pip install faster-whisper numpy") from exc
        self._np = np
        self._cfg = cfg
        self._log = logger
        self._last_lang = "en"
        use_cuda = False
        try:
            use_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            pass
        device = "cuda" if use_cuda else "cpu"
        compute = "float16" if use_cuda else "int8"
        cpu_threads = 0 if use_cuda else min(8, max(2, (os.cpu_count() or 4) // 2))
        try:
            self._model = WhisperModel(str(model_dir), device=device, compute_type=compute,
                                       cpu_threads=cpu_threads, num_workers=1,
                                       local_files_only=True)
        except Exception as exc:
            raise SpeechError(f"Could not load Whisper model at {model_dir}: {exc}") from exc
        self._log.info("Loaded Whisper model %s (%s, %s, threads=%d)",
                       model_dir.name, device, compute, cpu_threads)

    def _pick_en_hi(self, info: Any) -> tuple[str, float]:
        """Pick strictly between 'en' and 'hi' from language probs, else keep previous."""
        probs = dict(getattr(info, "all_language_probs", None) or ())
        p_en = float(probs.get("en", 0.0))
        p_hi = float(probs.get("hi", 0.0))
        if p_en > 0.0 or p_hi > 0.0:
            if max(p_en, p_hi) >= self._cfg.min_lang_prob:
                chosen = "hi" if p_hi > p_en else "en"
                self._last_lang = chosen
                return chosen, max(p_en, p_hi)
            return self._last_lang, max(p_en, p_hi)
        det = getattr(info, "language", "")
        prob = float(getattr(info, "language_probability", 0.0))
        if det in ("en", "hi"):
            self._last_lang = det
            return det, prob
        return self._last_lang, prob

    def _run_once(self, audio: Any, lang: Optional[str], prompt: str, hotwords: str) -> tuple[Iterable[Any], Any]:
        kwargs: dict[str, Any] = {
            "language": lang,
            "beam_size": self._cfg.beam_size,
            "temperature": self._cfg.temperature,
            "condition_on_previous_text": self._cfg.condition_on_previous_text,
            "compression_ratio_threshold": self._cfg.max_compression_ratio,
            "log_prob_threshold": self._cfg.min_avg_logprob,
            "no_speech_threshold": self._cfg.max_no_speech_prob,
            "without_timestamps": True,
            "initial_prompt": prompt or None,
            "vad_filter": False,
        }
        if hotwords:
            kwargs["hotwords"] = hotwords
        try:
            return self._model.transcribe(audio, **kwargs)  # lazy: nothing decoded yet
        except TypeError:
            kwargs.pop("hotwords", None)
            return self._model.transcribe(audio, **kwargs)

    def transcribe(self, pcm_16k: bytes, language_pref: str,
                   prompt: str = "", hotwords: str = "") -> TranscriptResult:
        np = self._np
        norm_pcm, rms, peak = normalize_utterance_pcm(pcm_16k, np)
        if rms < 35.0 or peak < 120:
            return TranscriptResult("", self._last_lang, 0.0, "low_energy")
        audio = np.frombuffer(norm_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return TranscriptResult("", self._last_lang, 0.0, "empty")
        forced = language_pref if language_pref in ("en", "hi") else None
        try:
            segs_it, info = self._run_once(audio, forced, prompt, hotwords)
            if forced is None:
                chosen_lang, lang_prob = self._pick_en_hi(info)
                if getattr(info, "language", None) not in ("en", "hi"):
                    segs_it, info = self._run_once(audio, chosen_lang, prompt, hotwords)
            else:
                chosen_lang = forced
                self._last_lang = forced
                lang_prob = float(getattr(info, "language_probability", 1.0))
            segs = list(segs_it)  # decode only once, after the language is settled
        except Exception as exc:
            raise SpeechError(f"Whisper transcription failed: {exc}") from exc

        text = " ".join(s.text.strip() for s in segs).strip()
        reason = is_hallucination(text, segs, self._cfg)
        avg_lp = sum(getattr(s, "avg_logprob", -0.5) for s in segs) / max(1, len(segs))
        conf = max(0.0, min(1.0, (1.0 + avg_lp) * 0.7 + lang_prob * 0.3))
        if reason:
            return TranscriptResult("", chosen_lang, conf, reason)
        return TranscriptResult(text, chosen_lang, conf)


class VoskSTT(SpeechRecognizer):
    """Fast English-only Vosk fallback STT reusing one recognizer + N-best hypotheses."""

    def __init__(self, model_dir: Path, sample_rate: int, logger: logging.Logger) -> None:
        try:
            import numpy as np
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError as exc:
            pkg = "numpy" if "numpy" in str(exc) else "vosk"
            raise ConfigError(f"Missing package '{pkg}'. Install with: pip install {pkg}") from exc
        SetLogLevel(-1)
        self._np = np
        self._sr = sample_rate
        self._log = logger
        self._lock = threading.Lock()
        try:
            self._model = Model(str(model_dir))
            self._rec = KaldiRecognizer(self._model, self._sr)
            self._rec.SetMaxAlternatives(5)
            self._rec.SetWords(True)
        except Exception as exc:
            raise SpeechError(f"Could not load Vosk model at {model_dir}: {exc}") from exc

    def transcribe(self, pcm_16k: bytes, language_pref: str,
                   prompt: str = "", hotwords: str = "") -> TranscriptResult:
        norm_pcm, rms, peak = normalize_utterance_pcm(pcm_16k, self._np)
        if rms < 35.0 or peak < 120:
            return TranscriptResult("", "en", 0.0, "low_energy")
        try:
            with self._lock:
                self._rec.Reset()
                self._rec.AcceptWaveform(norm_pcm)
                data = json.loads(self._rec.FinalResult())
            alts_raw = data.get("alternatives") or []
            if alts_raw:
                seen: list[str] = []
                for item in alts_raw:
                    cand = str(item.get("text", "")).strip()
                    if cand and cand not in seen:
                        seen.append(cand)
                text = seen[0] if seen else ""
                raw_conf = float(alts_raw[0].get("confidence", 0.0))
                conf = 0.0 if not text else min(0.99, max(0.50, 1.0 / (1.0 + math.exp(-raw_conf / 200.0))))
                return TranscriptResult(text, "en", conf, alternatives=tuple(seen))
            text = str(data.get("text", "")).strip()
            words = data.get("result") or []
            conf = (sum(float(w.get("conf", 0.7)) for w in words) / len(words)) if words else (0.65 if text else 0.0)
            return TranscriptResult(text, "en", conf, alternatives=(text,) if text else ())
        except Exception as exc:
            raise SpeechError(f"Vosk transcription failed: {exc}") from exc


def build_stt(selection: STTSelection, cfg: AgentConfig, logger: logging.Logger) -> SpeechRecognizer:
    """Construct the chosen STT recognizer."""
    if selection.engine == "whisper":
        return WhisperSTT(selection.model_dir, cfg.stt, logger)
    return VoskSTT(selection.model_dir, cfg.audio.sample_rate, logger)


# =============================================================================
# 7. HINGLISH NORMALIZER, TRANSLITERATION & NLU (TIER 1)
# =============================================================================
_DEV_CONSONANTS: Mapping[str, str] = MappingProxyType({
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
    "ळ": "l",
})
_DEV_VOWELS: Mapping[str, str] = MappingProxyType({
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
})
_DEV_MATRAS: Mapping[str, str] = MappingProxyType({
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o",
})
_DEV_DIGITS: Mapping[str, str] = MappingProxyType({
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
})
_VIRAMA = "्"
_NASALS = frozenset(("ं", "ँ"))
_NUKTA = "़"


def devanagari_to_roman(text: str) -> str:
    """Transliterate Devanagari words into clean Romanized Hinglish."""
    s = nfc(text)
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if i + 1 < n and s[i + 1] == _NUKTA and (ch + _NUKTA) in _DEV_CONSONANTS:
            ch = ch + _NUKTA
            i += 1
        if ch in _DEV_CONSONANTS:
            base = _DEV_CONSONANTS[ch]
            nxt = s[i + 1] if i + 1 < n else ""
            if nxt == _VIRAMA:
                out.append(base)
                i += 2
            elif nxt in _DEV_MATRAS:
                out.append(base + _DEV_MATRAS[nxt])
                i += 2
            else:
                # Word-final schwa deletion when not followed by matra/virama/nasal
                is_end = (i + 1 >= n) or not ("\u0900" <= nxt <= "\u097f")
                out.append(base if is_end and len(out) > 0 and out[-1] not in (" ", "") else base + "a")
                i += 1
        elif ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
            i += 1
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
            i += 1
        elif ch in _NASALS:
            out.append("n")
            i += 1
        elif ch == "ः":
            out.append("h")
            i += 1
        elif ch in _DEV_DIGITS:
            out.append(_DEV_DIGITS[ch])
            i += 1
        elif ch in ("\u0964", "\u0965"):
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_PHONETIC_PHRASES: tuple[tuple[str, str], ...] = (
    ("you tube", "youtube"), ("you do", "youtube"), ("your do", "youtube"), ("you too", "youtube"),
    ("your to", "youtube"), ("u tube", "youtube"), ("your tube", "youtube"), ("youtube's", "youtube"),
    ("open karo", "kholo"), ("open kar do", "kholo"), ("khol do", "kholo"), ("kholiye", "kholo"),
    ("chala do", "chalao"), ("scroll kar do", "scroll karo"), ("skrol karo", "scroll karo"),
    ("skraul karo", "scroll karo"), ("bandh karo", "band karo"), ("band kar do", "band karo"),
    ("kar do", "karo"), ("kijiye", "karo"),
)
_PHRASE_MAP: Mapping[str, str] = MappingProxyType(dict(_PHONETIC_PHRASES))
_PHRASE_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(sorted((re.escape(k) for k in _PHRASE_MAP), key=len, reverse=True)) + r")(?!\w)"
)
_CTX_OPEN_MISHEAR = re.compile(
    r"\b(?:often|upon|oven)\s+(?=(?:youtube|google|github|gmail|wikipedia|reddit|linkedin|channel|this|that)\b)"
)
_CTX_KHOLO_SITE = re.compile(
    r"\b(youtube|google|github|gmail|wikipedia|reddit|linkedin|tab|channel)\s+(?:follow|hollow|cholo|colo|kolo|call low|coal low)\b"
)
_CTX_KARO_MISHEAR = re.compile(r"\b(?:carlo|coral|caro|car row)\b")
_CTX_BAND_MISHEAR = re.compile(r"\b(?:bun|van|one)\s+(?:karo|follow|hollow)\b")

_PHONETIC_WORDS: Mapping[str, str] = MappingProxyType({
    "yootyoob": "youtube", "yutyoob": "youtube", "yutyub": "youtube", "yutub": "youtube",
    "yotube": "youtube", "yootub": "youtube", "yootube": "youtube", "utube": "youtube",
    "googal": "google", "gugal": "google", "gogle": "google", "gugl": "google", "gugala": "google",
    "githab": "github", "githb": "github", "gathab": "github", "gitahab": "github", "githaba": "github",
    "jeemel": "gmail", "gimel": "gmail", "jimal": "gmail", "jeemela": "gmail",
    "vikipidiya": "wikipedia", "wikipidiya": "wikipedia", "vikeepidiya": "wikipedia",
    "redit": "reddit", "reditt": "reddit",
    "linkdin": "linkedin", "linkdeen": "linkedin",
    "skrol": "scroll", "skraul": "scroll", "scrol": "scroll",
    "niche": "neeche", "nichey": "neeche", "neche": "neeche",
    "oopar": "upar", "uper": "upar", "upr": "upar",
    "piche": "peeche", "pichhe": "peeche", "peechhe": "peeche",
    "vapas": "wapas", "waapas": "wapas", "vaapas": "wapas",
    "aagey": "aage", "agey": "aage", "jaao": "jao",
    "khol": "kholo", "kholna": "kholo", "kholie": "kholo", "kholiye": "kholo",
    "bandh": "band", "bnd": "band",
    "mein": "me", "main": "me", "kee": "ki",
    "thoda": "thoda", "thodaa": "thoda",
    "pahla": "pehla", "pahala": "pehla", "pehle": "pehla", "pahle": "pehla",
    "doosra": "dusra", "doosara": "dusra", "dusara": "dusra", "doosre": "dusra", "dusre": "dusra",
    "tisra": "teesra", "teesara": "teesra", "tisara": "teesra", "teesre": "teesra", "tisre": "teesra",
    "pharsht": "first", "sekand": "second", "thard": "third",
    "rijalt": "result", "veediyo": "video", "vidiyo": "video", "batan": "button",
    "doobara": "dobara", "dobaara": "dobara",
    "vahi": "wahi", "wahee": "wahi",
    "daba": "dabao", "dabaao": "dabao",
    "taza": "taza", "taaza": "taza",
    "skreenshot": "screenshot", "skreen": "screen", "shot": "shot",
    "dat": "dot", "daat": "dot", "dot": "dot", "com": "com", "kom": "com",
    "slaish": "slash", "slesh": "slash",
    "tab": "tab", "taib": "tab", "teb": "tab",
    "entar": "enter", "entara": "enter",
    "ruko": "ruko", "rooko": "ruko",
    "chalu": "chalu", "chaalu": "chalu",
    "naya": "naya", "nayaa": "naya",
    "agla": "agla", "aglaa": "agla",
    "pichla": "pichla", "pichhla": "pichla", "pichhala": "pichla",
    "bata": "batao", "bataao": "batao",
    "dikha": "dikhao", "dikhaao": "dikhao",
    "khoj": "khojo", "khojoo": "khojo",
    "dhund": "dhundo", "dhoondo": "dhundo", "dhoondho": "dhundo",
    "samaraiz": "summarize", "samarais": "summarize",
    "padh": "padho", "padhoo": "padho",
})

_FILLERS = ("could you", "would you", "will you", "can you", "please", "kindly", "hey",
            "zara", "kripaya", "pleej")
_FILLER_ALT = "|".join(sorted((re.escape(f) for f in _FILLERS), key=len, reverse=True))
_LEADING_FILLERS = re.compile(rf"^(?:(?:{_FILLER_ALT})\s+)+")
_TRAILING_FILLERS = re.compile(rf"(?:\s+(?:{_FILLER_ALT}))+$")
_DISALLOWED_CHARS = re.compile(r"[^a-z0-9\s.\-'/:]")
_WHITESPACE = re.compile(r"\s+")


@functools.lru_cache(maxsize=64)
def _compile_alias_map(items: tuple[tuple[str, str], ...]) -> tuple["re.Pattern[str]", Mapping[str, str]]:
    clean = {k.lower(): v.lower() for k, v in items if k and v}
    alt = "|".join(sorted((re.escape(k) for k in clean), key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)"), MappingProxyType(clean)


def normalize_hinglish(text: str, extra_aliases: Mapping[str, str] = ()) -> str:
    """Transliterate Devanagari->Roman, strip fillers, and canonicalize Hinglish/phonetic tokens."""
    t = devanagari_to_roman(nfc(text)).lower()
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = _DISALLOWED_CHARS.sub(" ", t)
    t = _WHITESPACE.sub(" ", t).strip(" .")
    t = _LEADING_FILLERS.sub("", t)
    t = _TRAILING_FILLERS.sub("", t).strip(" .")
    t = _PHRASE_RE.sub(lambda m: _PHRASE_MAP[m.group(0)], t)
    t = _CTX_OPEN_MISHEAR.sub("open ", t)
    t = _CTX_KHOLO_SITE.sub(r"\1 kholo", t)
    t = _CTX_BAND_MISHEAR.sub("band karo", t)
    t = _CTX_KARO_MISHEAR.sub("karo", t)
    t = " ".join(_PHONETIC_WORDS.get(tok, tok) for tok in t.split())
    if isinstance(extra_aliases, Mapping) and extra_aliases:
        pat, amap = _compile_alias_map(tuple(sorted((str(k), str(v)) for k, v in extra_aliases.items())))
        t = pat.sub(lambda m: amap[m.group(0)], t)
    return _WHITESPACE.sub(" ", t).strip(" .")


@dataclass(frozen=True)
class IntentSpec:
    """Compiled Tier-1 intent."""
    name: str
    tool: str
    patterns: tuple["re.Pattern[str]", ...]
    phrases: tuple[str, ...]
    fixed_args: Mapping[str, Any]
    help_text: str


@dataclass(frozen=True)
class Intent:
    """Recognized Tier-1 intent."""
    name: str
    tool: str
    slots: Mapping[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    raw: str = ""


def build_intent_specs(defs: Sequence[IntentDef]) -> list[IntentSpec]:
    """Compile IntentDef table into IntentSpec objects."""
    specs: list[IntentSpec] = []
    for d in defs:
        try:
            patterns = tuple(re.compile(p) for p in d.patterns)
        except re.error as exc:
            raise ConfigError(f"Bad regex in intent '{d.name}': {exc}") from exc
        specs.append(IntentSpec(d.name, d.tool, patterns, d.phrases, d.fixed_args, d.help_text))
    return specs


def build_help_text(specs: Sequence[IntentSpec]) -> str:
    """Build concise multi-language command summary."""
    lines = ["Voice commands (English / Hindi / Hinglish):"]
    seen: set[str] = set()
    for s in specs:
        if s.help_text and s.help_text not in seen:
            seen.add(s.help_text)
            lines.append(f"  - {s.help_text}")
    lines.append("  - Macros: \"when I say <name> do <cmd>\" | \"jab main '<name>' bolun to <cmd>\"")
    lines.append("  - Corrections: \"no, I said <cmd>\" | \"nahi, maine <cmd> bola tha\"")
    return "\n".join(lines)


class IntentParser:
    """Tier-1 parser using ordered regex fullmatch + rapidfuzz.fuzz.ratio fallback."""

    def __init__(self, cfg: NLUConfig, specs: Sequence[IntentSpec]) -> None:
        try:
            from rapidfuzz import fuzz, process
        except ImportError as exc:
            raise ConfigError("Missing package 'rapidfuzz'. Install with: pip install rapidfuzz") from exc
        self._fuzz = fuzz
        self._process = process
        self._cfg = cfg
        self._specs = list(specs)
        self._phrases: list[str] = []
        self._owners: list[IntentSpec] = []
        for s in self._specs:
            for p in s.phrases:
                self._phrases.append(p)
                self._owners.append(s)

    def clarify_phrases(self) -> tuple[str, ...]:
        """Return representative phrase per phrase-bearing intent (for fast Tier-3 fallback)."""
        return tuple(s.phrases[0] for s in self._specs if s.phrases)

    def parse_normalized(self, norm: str, raw: str = "") -> Optional[Intent]:
        """Parse already-normalized Hinglish text into an Intent or None."""
        if not norm:
            return None
        for spec in self._specs:
            for pat in spec.patterns:
                m = pat.fullmatch(norm)
                if m:
                    slots: dict[str, Any] = dict(spec.fixed_args)
                    for k, v in m.groupdict().items():
                        if v and v.strip():
                            slots[k] = v.strip()
                    return Intent(spec.name, spec.tool, slots, 1.0, raw or norm)
        if self._phrases:
            best = self._process.extractOne(norm, self._phrases, scorer=self._fuzz.ratio,
                                            score_cutoff=self._cfg.fuzzy_threshold)
            if best is not None:
                _p, score, idx = best
                spec = self._owners[idx]
                conf = float(score) / 100.0
                if conf >= self._cfg.min_confidence:
                    return Intent(spec.name, spec.tool, dict(spec.fixed_args), conf, raw or norm)
        return None

    def parse(self, text: str, aliases: Mapping[str, str] = ()) -> Optional[Intent]:
        """Parse raw or normalized text into an Intent or None."""
        return self.parse_normalized(normalize_hinglish(text, aliases), raw=text)


# =============================================================================
# 8. BROWSER CONTROLLER + SINGLE-THREAD BROWSER SERVICE
# =============================================================================
_CRASH_MARKERS = (
    "has been closed", "target closed", "browser closed", "disconnected",
    "connection closed", "page crashed", "context or browser", "browser has been closed",
)


def ensure_http_url(url: str) -> str:
    """Validate that url uses http:// or https:// and has a host."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise BrowserError("Only http and https addresses are allowed.")
    return url


def _translate_playwright_error(exc: Exception) -> VoiceAgentError:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeout
        is_timeout = isinstance(exc, PlaywrightTimeout)
    except ImportError:
        is_timeout = False
    text = str(exc).strip()
    low = text.lower()
    first_line = text.splitlines()[0] if text else type(exc).__name__
    if "executable doesn't exist" in low or "playwright install" in low:
        return BrowserError("Chromium is not installed. Run: python -m playwright install chromium")
    if any(marker in low for marker in _CRASH_MARKERS):
        return BrowserCrashedError("The browser was closed or disconnected.")
    if is_timeout:
        return BrowserError("The page took too long to respond.")
    return BrowserError(first_line[:160])


def _guarded(fn: Callable[..., T]) -> Callable[..., T]:
    @functools.wraps(fn)
    def wrapper(self: "BrowserController", *args: Any, **kwargs: Any) -> T:
        try:
            return fn(self, *args, **kwargs)
        except VoiceAgentError:
            raise
        except Exception as exc:
            self._log.debug("Playwright error in %s", fn.__name__, exc_info=True)
            raise _translate_playwright_error(exc) from exc
    return wrapper


class BrowserController:
    """Playwright persistent-context wrapper owned exclusively by BrowserService thread."""

    def __init__(self, cfg: BrowserConfig, logger: logging.Logger) -> None:
        self._cfg = cfg
        self._log = logger
        self._pw: Any = None
        self._context: Any = None
        self._active: Any = None
        self._known: list[Any] = []
        self._closed = False

    @_guarded
    def start(self) -> None:
        """Start persistent Chromium context."""
        try:
            self._launch()
        except Exception:
            self._teardown()
            raise

    def _launch(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ConfigError("Missing package 'playwright'. Install with: pip install playwright") from exc
        self._closed = False
        self._pw = sync_playwright().start()
        kwargs: dict[str, Any] = {
            "user_data_dir": str(self._cfg.profile_dir),
            "headless": self._cfg.headless,
        }
        if self._cfg.headless:
            kwargs["viewport"] = {"width": self._cfg.viewport_width, "height": self._cfg.viewport_height}
        else:
            kwargs["no_viewport"] = True
            kwargs["args"] = ["--start-maximized"]
        if getattr(self, "_session_mode", "chromium") in ("brave", "brave-tor"):
            self._context = _launch_brave_cdp_into(self, kwargs)
        else:
            self._context = self._pw.chromium.launch_persistent_context(**kwargs)
        self._context.on("page", self._on_new_page)
        self._context.on("close", self._on_context_closed)
        pages = [p for p in self._context.pages if not p.is_closed()]
        for page in pages:
            self._adopt(page)
        if not pages:
            self._open_page()
        self._log.info("Browser started (headless=%s)", self._cfg.headless)

    def _teardown(self) -> None:
        context, pw = self._context, self._pw
        self._context = self._pw = self._active = None
        self._known = []
        if context is not None:
            try:
                context.close()
            except Exception as exc:
                self._log.debug("Context close error: %s", exc)
        if pw is not None:
            try:
                pw.stop()
            except Exception as exc:
                self._log.debug("Playwright stop error: %s", exc)
        _cleanup_brave_handles(self)

    def stop(self) -> None:
        """Close browser cleanly."""
        self._teardown()
        self._log.info("Browser stopped")

    def restart(self) -> None:
        """Restart browser after crash."""
        self._teardown()
        self.start()

    def idle(self) -> None:
        """Pump Playwright events so popups and manual closes are detected."""
        context = self._context
        if context is None or self._closed:
            return
        try:
            page = self._active
            if page is not None and not page.is_closed():
                page.wait_for_timeout(10)
            self._sync_pages(context)
        except Exception as exc:
            self._log.debug("Idle pump error: %s", exc)

    def _adopt(self, page: Any) -> None:
        page.set_default_timeout(self._cfg.action_timeout_ms)
        page.set_default_navigation_timeout(self._cfg.nav_timeout_ms)
        if page not in self._known:
            self._known.append(page)
        self._active = page

    def _on_new_page(self, page: Any) -> None:
        if page not in self._known:
            self._adopt(page)

    def _on_context_closed(self, *_: Any) -> None:
        self._closed = True

    def _require_context(self) -> Any:
        if self._context is None or self._closed:
            raise BrowserCrashedError("The browser window was closed.")
        return self._context

    def _live_pages(self, context: Any) -> list[Any]:
        return [p for p in context.pages if not p.is_closed()]

    def _sync_pages(self, context: Any) -> None:
        live = self._live_pages(context)
        self._known = [p for p in self._known if not p.is_closed()]
        for page in live:
            if page not in self._known:
                self._adopt(page)

    def _open_page(self) -> Any:
        page = self._require_context().new_page()
        self._adopt(page)
        return page

    def _page(self) -> Any:
        context = self._require_context()
        self._sync_pages(context)
        if self._active is None or self._active.is_closed():
            live = self._live_pages(context)
            if live:
                self._active = live[-1]
            else:
                self._open_page()
        return self._active

    @_guarded
    def goto(self, url: str) -> str:
        """Navigate active tab to an http(s) URL."""
        page = self._page()
        page.goto(ensure_http_url(url), wait_until="domcontentloaded")
        return str(page.url)

    @_guarded
    def scroll_by(self, dy: int) -> None:
        """Scroll vertically by dy pixels."""
        self._page().evaluate("dy => window.scrollBy(0, dy)", dy)

    @_guarded
    def scroll_to(self, top: bool) -> None:
        """Scroll to top or bottom."""
        script = ("() => window.scrollTo(0, 0)" if top else
                  "() => window.scrollTo(0, Math.max((document.body && document.body.scrollHeight) || 0, "
                  "document.documentElement ? document.documentElement.scrollHeight : 0))")
        self._page().evaluate(script)

    @_guarded
    def back(self) -> None:
        """History back."""
        if self._page().go_back(wait_until="domcontentloaded") is None:
            raise BrowserError("There is no previous page.")

    @_guarded
    def forward(self) -> None:
        """History forward."""
        if self._page().go_forward(wait_until="domcontentloaded") is None:
            raise BrowserError("There is no next page.")

    @_guarded
    def reload(self) -> None:
        """Reload active tab."""
        self._page().reload(wait_until="domcontentloaded")

    @_guarded
    def new_tab(self, url: Optional[str] = None) -> str:
        """Open a new tab and optionally navigate."""
        page = self._open_page()
        page.bring_to_front()
        if url:
            page.goto(ensure_http_url(url), wait_until="domcontentloaded")
        return str(page.url)

    @_guarded
    def close_tab(self) -> str:
        """Close active tab (keeps at least one tab open)."""
        context = self._require_context()
        page = self._page()
        if len(self._live_pages(context)) <= 1:
            self._open_page()
        page.close()
        self._known = [p for p in self._known if not p.is_closed()]
        live = self._live_pages(context)
        if live:
            if self._active is None or self._active.is_closed():
                self._active = live[-1]
            self._active.bring_to_front()
        return "Tab closed."

    @_guarded
    def close_all_tabs(self) -> str:
        """Close all tabs and leave one clean blank tab."""
        context = self._require_context()
        old = self._live_pages(context)
        fresh = self._open_page()
        for p in old:
            if p is not fresh and not p.is_closed():
                p.close()
        fresh.bring_to_front()
        return "All tabs closed."

    def _switch(self, step: int) -> str:
        context = self._require_context()
        self._page()
        live = self._live_pages(context)
        if len(live) < 2:
            raise BrowserError("There is only one tab open.")
        index = live.index(self._active) if self._active in live else 0
        self._active = live[(index + step) % len(live)]
        self._active.bring_to_front()
        return f"Tab {live.index(self._active) + 1} of {len(live)}."

    @_guarded
    def next_tab(self) -> str:
        """Switch to next tab."""
        return self._switch(1)

    @_guarded
    def prev_tab(self) -> str:
        """Switch to previous tab."""
        return self._switch(-1)

    @_guarded
    def switch_tab_n(self, index_1: int) -> str:
        """Switch to 1-based tab number."""
        context = self._require_context()
        self._page()
        live = self._live_pages(context)
        if index_1 < 1 or index_1 > len(live):
            raise BrowserError(f"Tab {index_1} does not exist (1..{len(live)} open).")
        self._active = live[index_1 - 1]
        self._active.bring_to_front()
        return f"Tab {index_1} of {len(live)}."

    @_guarded
    def current_url(self) -> str:
        """Return active page URL or empty string."""
        return str(self._page().url or "")

    @_guarded
    def try_click_text(self, text: str) -> bool:
        """Try clicking visible link/button/text without raising if absent."""
        page = self._page()
        pattern = re.compile(re.escape(text), re.IGNORECASE)
        for locator in (page.get_by_role("link", name=pattern, include_hidden=False),
                        page.get_by_role("button", name=pattern, include_hidden=False),
                        page.get_by_text(pattern).locator("visible=true")):
            for i in range(min(locator.count(), 4)):
                el = locator.nth(i)
                try:
                    if el.is_visible():
                        el.click(timeout=2000)
                        return True
                except Exception:
                    continue
        return False

    @_guarded
    def try_click_channel(self, name: str = "") -> Optional[str]:
        """Try clicking a visible channel link on YouTube."""
        page = self._page()
        sel = "ytd-channel-renderer a#main-link, ytd-channel-name a, a[href*='/@'], a[href*='/channel/'], a[href*='/c/']"
        loc = page.locator(sel)
        want = name.lower().strip()
        fallback = None
        for i in range(min(loc.count(), 20)):
            el = loc.nth(i)
            try:
                if not el.is_visible():
                    continue
                txt = (el.inner_text() or "").strip()
                href = (el.get_attribute("href") or "").strip()
                if not txt and not href:
                    continue
                if want and want in f"{txt} {href}".lower():
                    el.click(timeout=3000)
                    return txt or href
                if fallback is None and txt:
                    fallback = (el, txt)
            except Exception:
                continue
        if not want and fallback is not None:
            el, txt = fallback
            el.click(timeout=3000)
            return txt
        return None

    @_guarded
    def open_youtube_target(self, query: str, prefer: str = "channel") -> str:
        """Search YouTube for query and click top channel or video result."""
        page = self._page()
        url = f"https://www.youtube.com/results?search_query={quote_plus(query.strip())}"
        page.goto(url, wait_until="domcontentloaded")
        sel = ("ytd-channel-renderer a#main-link, a[href*='/@'], ytd-channel-name a, a#video-title"
               if prefer == "channel" else "a#video-title, ytd-video-renderer a, a[href*='watch']")
        try:
            page.wait_for_selector(sel, timeout=5000)
        except Exception:
            return query
        if prefer == "channel":
            hit = self.try_click_channel(query) or self.try_click_channel("")
            if hit:
                return hit
        label = self.click_nth("video", 1) if prefer == "video" else self.click_nth("result", 1)
        return label

    @_guarded
    def search_box_type(self, query: str) -> bool:
        """Locate visible page search box, type query, and press Enter."""
        page = self._page()
        sels = (
            "input[name='search_query']", "input[type='search']",
            "input[aria-label*='Search' i]", "input[placeholder*='Search' i]",
            "input[name='q']", "textarea[name='q']",
        )
        for sel in sels:
            loc = page.locator(sel)
            for i in range(min(loc.count(), 3)):
                el = loc.nth(i)
                try:
                    if el.is_visible():
                        el.click(timeout=2000)
                        el.fill(query)
                        el.press("Enter")
                        return True
                except Exception:
                    continue
        return False

    @_guarded
    def extract_search_answer(self, max_chars: int = 380) -> str:
        """Extract top clean answer/snippet from a web search results page."""
        page = self._page()
        try:
            page.wait_for_selector(".result__snippet, [data-result='snippet'], #search .VwiC3b, main p, article", timeout=3500)
        except Exception:
            pass
        txt = page.evaluate("""() => {
            const sels = ['.result__snippet', '[data-result="snippet"]', '[data-attrid]',
                          '#search .VwiC3b', 'article p', 'main p'];
            for (const s of sels) {
                const els = Array.from(document.querySelectorAll(s))
                    .filter(e => e.offsetParent !== null)
                    .map(e => (e.innerText || '').trim().replace(/\\s+/g, ' '))
                    .filter(t => t.length > 25);
                if (els.length > 0) return els.slice(0, 2).join(' ');
            }
            return (document.body && document.body.innerText) ? document.body.innerText : '';
        }""")
        cleaned = re.sub(r"\s+", " ", str(txt)).strip()
        return cleaned[:max_chars]

    @_guarded
    def click_text(self, text: str) -> str:
        """Click visible link, button, or matching text (case-insensitive)."""
        page = self._page()
        pattern = re.compile(re.escape(text), re.IGNORECASE)
        for locator in (page.get_by_role("link", name=pattern, include_hidden=False),
                        page.get_by_role("button", name=pattern, include_hidden=False),
                        page.get_by_text(pattern).locator("visible=true")):
            for i in range(min(locator.count(), 5)):
                el = locator.nth(i)
                if el.is_visible():
                    el.click(timeout=3000)
                    return text
        raise ElementNotFound(f"I couldn't find '{text}' on this page.")

    @_guarded
    def click_nth(self, role: str, n: int) -> str:
        """Click the 1-based Nth visible link, button, or result on the page."""
        page = self._page()
        if n < 1:
            raise ActionError("Index must be >= 1.")
        if role == "button":
            loc = page.get_by_role("button")
        elif role == "video":
            loc = page.locator("a#video-title, ytd-video-renderer a, video, a[href*='watch']")
        else:
            loc = page.get_by_role("link")
        visible: list[tuple[Any, str]] = []
        for i in range(min(loc.count(), 40)):
            el = loc.nth(i)
            try:
                if el.is_visible():
                    txt = (el.inner_text() or "").strip()
                    if role in ("result", "video") and len(txt) < 3:
                        continue
                    visible.append((el, txt))
                    if len(visible) >= n:
                        break
            except Exception:
                continue
        if len(visible) < n:
            raise ElementNotFound(f"Only {len(visible)} visible {role} item(s) found.")
        el, label = visible[n - 1]
        el.click()
        return label[:60] or f"{role} #{n}"

    @_guarded
    def focused_is_password(self) -> bool:
        """Return True if the focused element is a password field."""
        return bool(self._page().evaluate(
            "() => { const a = document.activeElement; "
            "return !!(a && a.tagName === 'INPUT' && (a.type || '').toLowerCase() === 'password'); }"))

    @_guarded
    def type_text(self, text: str) -> None:
        """Type text into focused element."""
        self._page().keyboard.type(text, delay=15)

    @_guarded
    def press_key(self, key: str) -> None:
        """Press keyboard key."""
        self._page().keyboard.press(key)

    @_guarded
    def screenshot(self, path: Path) -> Path:
        """Save PNG screenshot."""
        self._page().screenshot(path=str(path))
        return path

    @_guarded
    def extract_text(self, limit: int = 3500) -> str:
        """Extract compact visible page text."""
        txt = self._page().evaluate(
            "() => (document.body && document.body.innerText) ? document.body.innerText : ''")
        return re.sub(r"\s+", " ", str(txt)).strip()[:limit]

    @_guarded
    def snapshot(self) -> dict[str, Any]:
        """Compact page snapshot (url, title, top visible links & buttons with indexes)."""
        page = self._page()
        data = page.evaluate("""() => {
            const take = (sel) => Array.from(document.querySelectorAll(sel))
                .filter(e => e.offsetParent !== null)
                .map(e => (e.innerText || e.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' '))
                .filter(t => t.length > 0).slice(0, 10)
                .map((t, i) => ({index: i + 1, text: t.slice(0, 60)}));
            return {url: location.href, title: document.title, links: take('a'), buttons: take('button')};
        }""")
        return dict(data)

    @_guarded
    def video_control(self, action: str, seconds: int = 10) -> str:
        """Control HTML5 video element (play, pause, fullscreen, seek)."""
        res = self._page().evaluate("""([act, sec]) => {
            const v = document.querySelector('video');
            if (!v) return 'no_video';
            if (act === 'play') { v.play(); return 'playing'; }
            if (act === 'pause') { v.pause(); return 'paused'; }
            if (act === 'fullscreen') {
                if (document.fullscreenElement) { document.exitFullscreen(); return 'exited fullscreen'; }
                (v.requestFullscreen ? v : document.documentElement).requestFullscreen();
                return 'fullscreen';
            }
            if (act === 'seek') { v.currentTime = Math.max(0, v.currentTime + sec); return 'seeked'; }
            return 'unknown';
        }""", [action, seconds])
        if res == "no_video":
            raise ElementNotFound("No video player found on this page.")
        return str(res)


_STOP = object()


class BrowserService:
    """Dedicated single worker thread owning Playwright sync API."""

    def __init__(self, cfg: BrowserConfig, logger: logging.Logger,
                 mode: str = "chromium", name: str = "default") -> None:
        self._cfg = cfg
        self._log = logger
        self.mode = mode
        self.name = name
        self._jobs: "queue.Queue[Any]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._start_error: Optional[BaseException] = None

    def start(self) -> None:
        """Start Playwright worker and wait until ready."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run, name=f"browser-{self.name}", daemon=True)
        self._thread.start()
        wait_s = max(self._cfg.start_timeout_s, 30.0) if self.mode in ("brave", "brave-tor") else self._cfg.start_timeout_s
        if not self._ready.wait(wait_s):
            raise BrowserError("The browser did not start in time.")
        if self._start_error is not None:
            err = self._start_error
            raise err if isinstance(err, VoiceAgentError) else BrowserError(str(err))

    def submit(self, fn: Callable[[BrowserController], T], timeout: Optional[float] = None) -> T:
        """Submit callable to browser worker and wait for result."""
        if self._thread is None or not self._thread.is_alive():
            raise BrowserError("The browser is not running.")
        fut: "concurrent.futures.Future[T]" = concurrent.futures.Future()
        self._jobs.put((fn, fut))
        try:
            return fut.result(timeout or self._cfg.call_timeout_s)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            raise BrowserError("The browser took too long to respond.") from None

    def stop(self) -> None:
        """Shut down browser worker cleanly."""
        thread = self._thread
        if thread is None:
            return
        self._jobs.put(_STOP)
        thread.join(timeout=15)
        self._thread = None

    def _run(self) -> None:
        ctrl = BrowserController(self._cfg, self._log)
        ctrl._session_mode = self.mode
        try:
            ctrl.start()
        except BaseException as exc:
            self._start_error = exc
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                try:
                    job = self._jobs.get(timeout=0.5)
                except queue.Empty:
                    ctrl.idle()
                    continue
                if job is _STOP:
                    break
                fn, fut = job
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    fut.set_result(self._execute(ctrl, fn))
                except BaseException as exc:
                    fut.set_exception(exc)
        finally:
            ctrl.stop()
            self._drain()

    def _execute(self, ctrl: BrowserController, fn: Callable[[BrowserController], T]) -> T:
        try:
            return fn(ctrl)
        except BrowserCrashedError as exc:
            self._log.warning("Browser crashed (%s); restarting and retrying once.", exc)
            ctrl.restart()
            return fn(ctrl)

    def _drain(self) -> None:
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                return
            if job is not _STOP:
                _fn, fut = job
                if fut.set_running_or_notify_cancel():
                    fut.set_exception(BrowserError("The browser is shutting down."))


# =============================================================================
# 9. TOOLS, ACTION REGISTRY, SAFETY & SITE RESOLVER
# =============================================================================
_TLDS = frozenset(
    "com org net edu gov io co ai dev app info tv me xyz uk in us de fr jp ca au it es nl ru cn "
    "br se ch no fi pl eu biz online site tech cloud blog wiki news".split())
_DOMAIN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?P<tld>[a-z]{2,})(?::\d{2,5})?(?:[/?#]\S*)?$")
_BLOCKED_SCHEMES = frozenset(
    ("javascript", "data", "file", "about", "chrome", "view-source", "ftp", "blob"))
KEY_MAP: Mapping[str, str] = MappingProxyType({
    "enter": "Enter", "return": "Enter", "escape": "Escape", "tab": "Tab",
    "space": "Space", "backspace": "Backspace", "up": "ArrowUp", "down": "ArrowDown",
    "left": "ArrowLeft", "right": "ArrowRight", "page up": "PageUp", "page down": "PageDown",
    "upar": "ArrowUp", "neeche": "ArrowDown",
})
ORDINAL_MAP: Mapping[str, int] = MappingProxyType({
    "first": 1, "1st": 1, "1": 1, "pehla": 1,
    "second": 2, "2nd": 2, "2": 2, "dusra": 2,
    "third": 3, "3rd": 3, "3": 3, "teesra": 3,
    "fourth": 4, "4th": 4, "4": 4, "chautha": 4,
    "fifth": 5, "5th": 5, "5": 5, "panchva": 5,
})


class SiteTarget(NamedTuple):
    """Resolved destination: 'url' or 'search'."""
    kind: str
    value: str


class SiteResolver:
    """Resolve spoken sites, profile favorites/aliases, and domains to http(s) URLs."""

    def __init__(self, browser_cfg: BrowserConfig, nlu_cfg: NLUConfig) -> None:
        try:
            from rapidfuzz import fuzz, process
        except ImportError as exc:
            raise ConfigError("Missing package 'rapidfuzz'. Install with: pip install rapidfuzz") from exc
        self._fuzz, self._process = fuzz, process
        self._cfg = browser_cfg
        self._threshold = nlu_cfg.site_fuzzy_threshold

    def resolve(self, spoken: str, profile: Optional[UserProfile] = None) -> SiteTarget:
        """Resolve spoken text to a URL or a web-search fallback."""
        norm = normalize_hinglish(spoken, profile.aliases if profile else {})
        original = norm.strip(" .")
        if not original:
            raise ActionError("No site was given.")
        scheme = re.match(r"^([a-z][a-z0-9+.-]*):", original)
        if scheme and scheme.group(1) in _BLOCKED_SCHEMES:
            raise ActionError("Only http and https addresses are allowed.")
        if "://" in original:
            if not original.startswith(("http://", "https://")) or not urlparse(original).netloc:
                raise ActionError("Only http and https addresses are allowed.")
            return SiteTarget("url", original)
        text = re.sub(r"\s+dot\s+", ".", original)
        text = re.sub(r"\s+slash\s+", "/", text)
        text = re.sub(r"^w w w\.", "www.", text)
        host, sep, rest = text.partition("/")
        if " " in host and re.fullmatch(r"[a-z0-9 .-]+\.[a-z]{2,}", host):
            text = host.replace(" ", "") + sep + rest
        m = _DOMAIN_RE.match(text)
        if m and m.group("tld") in _TLDS:
            return SiteTarget("url", "https://" + text)

        sites = dict(self._cfg.sites)
        if profile:
            sites.update(profile.favorite_sites)
        canon: dict[str, str] = {k: k for k in sites}
        if profile:
            for al, tgt in profile.aliases.items():
                if tgt in sites:
                    canon[al] = tgt
        compact = {k.replace(" ", ""): v for k, v in canon.items()}
        hit = canon.get(original) or compact.get(original.replace(" ", ""))
        if hit is None:
            best = self._process.extractOne(original, list(canon), scorer=self._fuzz.ratio,
                                            score_cutoff=self._threshold)
            if best is not None:
                hit = canon[best[0]]
        if hit is not None:
            return SiteTarget("url", ensure_http_url(sites[hit]))
        return SiteTarget("search", original)

    def search_url(self, query: str, engine: Optional[str] = None,
                   profile: Optional[UserProfile] = None) -> str:
        """Build search URL for DuckDuckGo/Google/YouTube/profile search engine."""
        eng = (engine or self._cfg.search_engine).lower()
        if eng in self._cfg.search_engines:
            tmpl = self._cfg.search_engines[eng]
        elif profile and profile.custom_search_engine:
            tmpl = profile.custom_search_engine
        else:
            tmpl = self._cfg.search_engines["duckduckgo"]
        return tmpl.format(query=quote_plus(query.strip()))

    def url_for_site(self, spoken: str, profile: Optional[UserProfile] = None) -> str:
        """Resolve to final http(s) URL."""
        tgt = self.resolve(spoken, profile)
        return tgt.value if tgt.kind == "url" else self.search_url(tgt.value, profile=profile)


@dataclass(frozen=True)
class ToolSpec:
    """JSON-schema specification for a registered tool (shared by Tier 1/2/3)."""
    name: str
    description: str
    required_args: tuple[str, ...] = ()
    arg_types: Mapping[str, type | tuple[type, ...]] = field(default_factory=dict)
    destructive: bool = False


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("open_site", "Open website, domain, or matching on-page item", ("site",), {"site": str}),
    ToolSpec("open_channel", "Open a YouTube channel by name or context", ("name",), {"name": str}),
    ToolSpec("play_media", "Search YouTube and play top video", ("query",), {"query": str}),
    ToolSpec("search", "Web or site search", ("query",), {"query": str, "engine": str}),
    ToolSpec("search_in_page", "Search inside current webpage search bar", ("query",), {"query": str}),
    ToolSpec("answer_question", "Answer a general question via LLM or web search", ("query",), {"query": str}),
    ToolSpec("click_text", "Click link, button, or text", ("text",), {"text": str}),
    ToolSpec("click_nth", "Click 1-based Nth result/link/button", ("n",), {"role": str, "n": (int, str)}),
    ToolSpec("type_text", "Type text into focused field", ("text",), {"text": str}),
    ToolSpec("press_key", "Press keyboard key", ("key",), {"key": str}),
    ToolSpec("scroll", "Scroll page up/down/top/bottom", ("direction",), {"direction": str, "amount": str}),
    ToolSpec("back", "Go back"),
    ToolSpec("forward", "Go forward"),
    ToolSpec("reload", "Reload page"),
    ToolSpec("tabs", "Manage tabs: list, new, close, close_all, next, prev, switch", ("action",),
             {"action": str, "site": str, "index": (int, str), "target": str}),
    ToolSpec("open_tabs", "Open multiple websites or URLs in parallel new tabs", ("sites",),
             {"sites": (list, str)}),
    ToolSpec("browser_session", "Manage multiple Brave/Tor browser sessions: new, switch, list, close",
             ("action",), {"action": str, "mode": str, "target": str}),
    ToolSpec("api_quota", "Check Gemini/Groq daily API quota or clear plan cache", ("action",),
             {"action": str, "provider": str, "key": str}),
    ToolSpec("screenshot", "Save PNG screenshot"),
    ToolSpec("read_page", "Extract main text of page"),
    ToolSpec("summarize_page", "Summarize active page"),
    ToolSpec("video_control", "Video player control: play, pause, fullscreen, seek", ("action",),
             {"action": str, "direction": str, "seconds": (int, str)}),
    ToolSpec("set_volume", "System audio volume control", (), {"mode": str, "level": (int, str)}),
    ToolSpec("open_app", "Open allowlisted desktop app", ("name",), {"name": str}),
    ToolSpec("open_folder", "Open allowlisted folder", ("name",), {"name": str}),
    ToolSpec("set_timer", "Set countdown timer", ("amount",), {"amount": (int, str), "unit": str}),
    ToolSpec("take_note", "Save note to data/notes.md", ("text",), {"text": str}),
    ToolSpec("tell_time", "Tell current time or date", (), {"kind": str}),
    ToolSpec("pause_agent", "Pause voice command execution"),
    ToolSpec("resume_agent", "Resume voice command execution"),
    ToolSpec("help", "List supported commands"),
    ToolSpec("exit_agent", "Exit agent cleanly"),
)
TOOL_SPEC_MAP: Mapping[str, ToolSpec] = MappingProxyType({t.name: t for t in TOOL_SPECS})


@dataclass(frozen=True)
class PlanStep:
    """Single validated tool invocation."""
    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPlan:
    """Ordered plan from Tier 1 or Tier 2 with confirmation text."""
    steps: tuple[PlanStep, ...]
    say_text: str = ""
    source: str = "tier1"


@dataclass(frozen=True)
class ActionResult:
    """Outcome returned by ActionRegistry.dispatch()."""
    ok: bool
    message: str
    speak: str = ""
    should_exit: bool = False
    pause_delta: Optional[bool] = None
    needs_confirm: Optional[str] = None
    needs_slot: Optional[str] = None
    last_url: str = ""
    last_target: str = ""


ActionHandler = Callable[[dict[str, Any], bool], ActionResult]


class ActionRegistry:
    """Maps tool names to safe handlers; dispatch() never raises."""

    def __init__(self, logger: logging.Logger) -> None:
        self._handlers: dict[str, ActionHandler] = {}
        self._log = logger

    def register(self, tool: str, handler: ActionHandler) -> None:
        """Register handler for a tool name."""
        self._handlers[tool] = handler

    def validate(self, tools: Iterable[str]) -> None:
        """Ensure every referenced tool has a handler."""
        missing = sorted(set(tools) - set(self._handlers))
        if missing:
            raise ConfigError(f"Missing handler(s) for tools: {', '.join(missing)}")

    def dispatch(self, step: PlanStep, confirmed: bool = False) -> ActionResult:
        """Execute one PlanStep safely; converts all exceptions to ActionResult."""
        handler = self._handlers.get(step.tool)
        if handler is None:
            return ActionResult(False, f"Unknown tool '{step.tool}'.")
        try:
            return handler(dict(step.args), confirmed)
        except VoiceAgentError as exc:
            self._log.info("Tool %s failed: %s", step.tool, exc)
            return ActionResult(False, str(exc), speak=str(exc))
        except Exception:
            self._log.exception("Unexpected error in tool %s", step.tool)
            return ActionResult(False, "Something went wrong executing that step.",
                                speak="Maaf kijiye, command fail ho gaya.")


class AgentTools:
    """Concrete tool implementations backed by BrowserService, ProfileStore, and OS safety guards."""

    def __init__(self, service: Optional[Any], cfg: AgentConfig,
                 profiles: ProfileStore, resolver: SiteResolver, help_text: str,
                 llm: Optional[Any], timer_cb: Callable[[str], None],
                 logger: logging.Logger,
                 keys: Optional["APIKeyStore"] = None,
                 quota: Optional["QuotaRotator"] = None,
                 cache: Optional["PlanCache"] = None) -> None:
        self._service = service
        self._cfg = cfg
        self._profiles = profiles
        self._resolver = resolver
        self._help = help_text
        self._llm = llm
        self._timer_cb = timer_cb
        self._log = logger
        self._keys = keys
        self._quota = quota
        self._cache = cache
        self._timers: list[threading.Timer] = []
        self._last_channel: str = ""

    def register(self, reg: ActionRegistry) -> None:
        """Register every tool in TOOL_SPECS."""
        mapping: dict[str, ActionHandler] = {
            "open_site": self._open_site,
            "open_channel": self._open_channel,
            "play_media": self._play_media,
            "search": self._search,
            "search_in_page": self._search_in_page,
            "answer_question": self._answer_question,
            "click_text": self._click_text,
            "click_nth": self._click_nth,
            "type_text": self._type_text,
            "press_key": self._press_key,
            "scroll": self._scroll,
            "back": self._back,
            "forward": self._forward,
            "reload": self._reload,
            "tabs": self._tabs_v2,
            "open_tabs": self._open_tabs,
            "browser_session": self._browser_session,
            "api_quota": self._api_quota,
            "screenshot": self._screenshot,
            "read_page": self._read_page,
            "summarize_page": self._summarize_page,
            "video_control": self._video_control,
            "set_volume": self._set_volume,
            "open_app": self._open_app,
            "open_folder": self._open_folder,
            "set_timer": self._set_timer,
            "take_note": self._take_note,
            "tell_time": self._tell_time,
            "pause_agent": lambda a, c: ActionResult(True, "Paused.", "Theek hai, ruka hoon.", pause_delta=True),
            "resume_agent": lambda a, c: ActionResult(True, "Resumed.", "Theek hai, main sun raha hoon.", pause_delta=False),
            "help": lambda a, c: ActionResult(True, self._help, "Supported commands screen par hain."),
            "exit_agent": lambda a, c: ActionResult(True, "Goodbye.", "Alvida!", should_exit=True),
        }
        for name, fn in mapping.items():
            reg.register(name, fn)

    def cancel_timers(self) -> None:
        """Cancel all active countdown timers on shutdown."""
        for t in self._timers:
            t.cancel()
        self._timers.clear()

    def _run(self, fn: Callable[[BrowserController], T]) -> T:
        if self._service is None:
            raise BrowserError("Browser is not available.")
        return self._service.submit(fn)

    def _tabs_v2(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        action = str(args.get("action", "")).lower().strip()
        target = str(args.get("target", "") or "").strip()
        if action == "list":
            items = self._run(_browser_list_tabs)
            if not items:
                return ActionResult(True, "No open tabs.", "Koi tab khula nahi hai.")
            lines = [f"Open tabs ({len(items)}):"]
            for it in items:
                mark = "*" if it["active"] else " "
                title = (it["title"] or it["url"] or "(blank)")[:48]
                lines.append(f"  [{it['index']}{mark}] {title}  ({it['url'][:64]})")
            return ActionResult(True, "\n".join(lines), f"{len(items)} tabs khule hain.")
        if action in ("switch", "close") and target:
            def _do_target(b: BrowserController) -> str:
                idx = _browser_find_tab_index(b, target)
                if action == "switch":
                    return b.switch_tab_n(idx)
                b.switch_tab_n(idx)
                return b.close_tab()

            msg = self._run(_do_target)
            speak = "Tab par aa gaya." if action == "switch" else "Tab band kar diya."
            return ActionResult(True, msg, speak)
        return self._tabs(args, confirmed)

    def _open_tabs(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        raw_sites = args.get("sites", "")
        if isinstance(raw_sites, (list, tuple)):
            parts = [str(x).strip() for x in raw_sites if str(x).strip()]
        else:
            cleaned = re.sub(r"\s+in\s+(?:new\s+|separate\s+)?tabs?$", "", str(raw_sites).strip(), flags=re.I)
            raw_parts = [p.strip() for p in re.split(r"\s*,\s*|\s+\band\b\s+|\s+\baur\b\s+", cleaned, flags=re.I)
                         if p.strip()]
            parts = _split_merged_sites(raw_parts, self._resolver, self._profiles.get())
        if not parts:
            raise ActionError("No sites specified to open in tabs.")
        prof = self._profiles.get()
        urls: list[str] = []
        labels: list[str] = []
        for item in parts[:6]:
            tgt = self._resolver.resolve(item, prof)
            urls.append(tgt.value if tgt.kind == "url" else self._resolver.search_url(tgt.value, profile=prof))
            labels.append(item)
        opened = self._run(lambda b: _browser_open_many_tabs(b, urls))
        return ActionResult(
            True,
            f"Opened {len(opened)} tabs: {', '.join(labels)}",
            f"{len(opened)} naye tabs khol diye.",
            last_url=opened[-1][1] if opened else "",
            last_target=", ".join(labels),
        )

    def _browser_session(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        if not isinstance(self._service, BrowserPoolService):
            raise BrowserError("Multi-browser pool is unavailable.")
        action = str(args.get("action", "list")).lower().strip()
        mode_raw = str(args.get("mode", "") or "").lower().strip()
        target = str(args.get("target", "") or "").strip()
        mode: Optional[str] = None
        if "tor" in mode_raw or "private" in mode_raw:
            mode = "brave-tor"
        elif "chromium" in mode_raw or "chrome" in mode_raw:
            mode = "chromium"
        elif "brave" in mode_raw:
            mode = "brave"
        if action == "list":
            rows = self._service.list_sessions()
            if not rows:
                return ActionResult(
                    True,
                    f"No active browser launched yet (lazy mode: {self._service.default_mode()}).",
                    "Abhi koi browser khula nahi hai.",
                )
            lines = [f"Browser windows ({len(rows)}):"]
            for r in rows:
                mark = "*" if r["active"] else " "
                lines.append(f"  [{r['index']}{mark}] {r['name']} ({r['mode']}, {r['tabs']} tabs) {r['url'][:55]}")
            return ActionResult(True, "\n".join(lines), f"{len(rows)} browsers khule hain.")
        if action == "new":
            ses_name, actual_mode, note = self._service.open_session(name=target or None, mode=mode)
            return ActionResult(
                True,
                f"Opened browser '{ses_name}' ({actual_mode}). {note}".strip(),
                f"Naya {actual_mode} browser {ses_name} khol diya.",
                last_target=ses_name,
            )
        if action == "switch":
            if not target:
                raise ActionError("Specify browser name or number to switch to.")
            ses_name, actual_mode, url = self._service.switch_session(target)
            return ActionResult(
                True,
                f"Switched to browser '{ses_name}' ({actual_mode}) - {url}",
                f"{ses_name} browser par aa gaya.",
                last_target=ses_name,
                last_url=url,
            )
        if action == "close":
            closed_name = self._service.close_session(target or None)
            return ActionResult(
                True,
                f"Closed browser '{closed_name}'.",
                f"{closed_name} browser band kar diya.",
            )
        raise ActionError(f"Unsupported browser action '{action}'.")

    def _api_quota(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        action = str(args.get("action", "status")).lower().strip()
        if action == "clear_cache":
            if self._cache is not None:
                n = self._cache.clear()
                return ActionResult(True, f"Cleared {n} cached plan(s).", "Plan cache saaf kar diya.")
            return ActionResult(True, "Plan cache not active.", "Plan cache active nahi hai.")
        if action in ("set_key", "add_key") and self._keys is not None:
            provider = str(args.get("provider", "")).lower().strip()
            raw_key = str(args.get("key", "")).strip()
            if not provider or not raw_key:
                raise ActionError("Usage: set gemini key <KEY>  or  set groq key <KEY>")
            total = self._keys.add_key(provider, raw_key)
            if self._quota is not None:
                self._quota.clear_key_cooldown(provider, raw_key)
            return ActionResult(True, f"Saved {provider} key ({mask_secret(raw_key)}). Total keys: {total}.",
                                f"{provider} key save ho gayi.")
        lines: list[str] = []
        if self._quota is not None:
            lines.extend(self._quota.summary_lines())
        else:
            lines.append("Quota tracker unavailable.")
        if self._cache is not None:
            lines.append(f"Plan cache: {self._cache.size()} cached phrase(s)")
        return ActionResult(True, "\n".join(lines), "API quota screen par hai.")

    def _open_site(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        site = str(args.get("site", "")).strip()
        prof = self._profiles.get()
        tgt = self._resolver.resolve(site, prof)
        if tgt.kind == "url":
            final = self._run(lambda b: b.goto(tgt.value))
            return ActionResult(True, f"Opened {final}", f"Theek hai, {site} khol raha hoon.",
                                last_url=final, last_target=site)
        low = tgt.value.lower().strip()
        cur_url = self._run(lambda b: b.current_url())
        has_page = bool(cur_url and cur_url.startswith(("http://", "https://")))
        if has_page:
            if low in ("this", "that", "it", "this link", "that link", "this result", "that result"):
                label = self._run(lambda b: b.click_nth("result", 1))
                return ActionResult(True, f"Opened: {label}", f"{label[:40]} khol diya.", last_target=label)
            if low in ("this video", "that video", "video"):
                label = self._run(lambda b: b.click_nth("video", 1))
                return ActionResult(True, f"Opened video: {label}", "Video khol diya.", last_target=label)
            if self._run(lambda b: b.try_click_text(tgt.value)):
                return ActionResult(True, f"Clicked '{tgt.value}'.", f"{tgt.value} khol diya.",
                                    last_target=tgt.value)
            if "youtube.com" in cur_url.lower():
                url = self._resolver.search_url(tgt.value, "youtube", prof)
                final = self._run(lambda b: b.goto(url))
                return ActionResult(True, f"Searching YouTube for '{tgt.value}'.",
                                    f"YouTube par {tgt.value} khoj raha hoon.",
                                    last_url=final, last_target=tgt.value)
        url = self._resolver.search_url(tgt.value, profile=prof)
        final = self._run(lambda b: b.goto(url))
        return ActionResult(True, f"Opened {final}", f"{tgt.value} search kar raha hoon.",
                            last_url=final, last_target=tgt.value)

    def _open_channel(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        raw = str(args.get("name", "")).strip()
        if not raw or raw == "__CONTEXT__":
            cur = self._run(lambda b: b.current_url())
            if "youtube.com" in cur.lower():
                clicked = self._run(lambda b: b.try_click_channel(""))
                if clicked:
                    self._last_channel = clicked
                    return ActionResult(True, f"Opened channel: {clicked}",
                                        f"{clicked} channel khol diya.", last_target=clicked)
            if self._last_channel:
                hit = self._run(lambda b: b.open_youtube_target(self._last_channel, prefer="channel"))
                return ActionResult(True, f"Opened channel: {hit}", f"{hit} channel khol diya.",
                                    last_target=hit)
            return ActionResult(False, "YouTube is open. Which channel should I open?",
                                speak="Kaunsa channel kholna hai?", needs_slot="open_channel")
        hit = self._run(lambda b: b.open_youtube_target(raw, prefer="channel"))
        self._last_channel = raw
        return ActionResult(True, f"Opened channel: {hit}", f"{raw} channel khol diya.", last_target=hit)

    def _play_media(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ActionError("Nothing specified to play.")
        if query.lower() in ("video", "the video", "this", "it"):
            res = self._run(lambda b: b.video_control("play", 0))
            return ActionResult(True, f"Video: {res}.", f"Video {res}.")
        label = self._run(lambda b: b.open_youtube_target(query, prefer="video"))
        return ActionResult(True, f"Playing: {label}", f"{query} chala raha hoon.", last_target=query)

    def _search(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ActionError("Search query is empty.")
        engine = args.get("engine")
        url = self._resolver.search_url(query, str(engine) if engine else None, self._profiles.get())
        self._run(lambda b: b.goto(url))
        return ActionResult(True, f"Searching for '{query}'.", f"{query} search kar raha hoon.",
                            last_url=url, last_target=query)

    def _search_in_page(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ActionError("Search query is empty.")
        if self._run(lambda b: b.search_box_type(query)):
            return ActionResult(True, f"Searched on page for '{query}'.",
                                f"{query} search kar raha hoon.", last_target=query)
        return self._search({"query": query}, confirmed)

    def _answer_question(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ActionError("Question is empty.")
        if self._llm is not None:
            ans = self._llm.answer(query)
            if ans:
                return ActionResult(True, ans, ans[:220], last_target=query)
        url = self._resolver.search_url(query, profile=self._profiles.get())
        self._run(lambda b: b.goto(url))
        snippet = self._run(lambda b: b.extract_search_answer(360))
        msg = snippet if snippet else f"Searched for '{query}'."
        return ActionResult(True, msg, msg[:220], last_url=url, last_target=query)

    def _click_text(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        spoken = str(args.get("text", "")).strip()
        target = re.sub(r"\s+(?:button|link)$", "", spoken) or spoken
        if not confirmed and re.search(r"\b(download|delete|remove|submit payment)\b", target, re.I):
            return ActionResult(False, f"Confirm clicking '{target}'? Say yes/haan.",
                                needs_confirm=f"Kya main '{target}' click karun?")
        self._run(lambda b: b.click_text(target))
        return ActionResult(True, f"Clicked '{target}'.", f"{target} click kar diya.", last_target=target)

    def _click_nth(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        ord_raw = str(args.get("n") or args.get("ordinal") or "1").lower()
        n = int(ord_raw) if ord_raw.isdigit() else ORDINAL_MAP.get(ord_raw, 0)
        if n < 1:
            raise ActionError(f"Invalid ordinal '{ord_raw}'.")
        role = str(args.get("role", "link")).lower()
        label = self._run(lambda b: b.click_nth(role, n))
        return ActionResult(True, f"Clicked #{n}: {label}", f"Number {n} khol diya.", last_target=label)

    def _type_text(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        text = str(args.get("text", ""))
        if not text:
            raise ActionError("No text to type.")
        if not confirmed and self._run(lambda b: b.focused_is_password()):
            return ActionResult(False, "Password field focused; confirm typing? Say yes/haan.",
                                needs_confirm="Password field mein type karna hai, confirm karein?")
        self._run(lambda b: b.type_text(text))
        return ActionResult(True, f"Typed '{text}'.", "Type kar diya.")

    def _press_key(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        spoken = str(args.get("key", "")).lower().strip()
        key = KEY_MAP.get(spoken)
        if key is None:
            raise ActionError(f"Unsupported key '{spoken}'.")
        self._run(lambda b: b.press_key(key))
        return ActionResult(True, f"Pressed {spoken}.", f"{spoken} daba diya.")

    def _scroll(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        direction = str(args.get("direction", "down")).lower()
        if direction == "top":
            self._run(lambda b: b.scroll_to(True))
            return ActionResult(True, "Scrolled to top.", "Sabse upar aa gaya.")
        if direction == "bottom":
            self._run(lambda b: b.scroll_to(False))
            return ActionResult(True, "Scrolled to bottom.", "Sabse neeche aa gaya.")
        px = self._cfg.browser.small_scroll_px if args.get("amount") else self._cfg.browser.default_scroll_px
        sign = -1 if direction == "up" else 1
        self._run(lambda b: b.scroll_by(sign * px))
        return ActionResult(True, f"Scrolled {direction}.",
                            "Upar scroll kiya." if sign < 0 else "Neeche scroll kiya.")

    def _back(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        self._run(lambda b: b.back())
        return ActionResult(True, "Went back.", "Peeche chala gaya.")

    def _forward(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        self._run(lambda b: b.forward())
        return ActionResult(True, "Went forward.", "Aage chala gaya.")

    def _reload(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        self._run(lambda b: b.reload())
        return ActionResult(True, "Page reloaded.", "Page reload kar diya.")

    def _tabs(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        act = str(args.get("action", "new")).lower()
        if act == "new":
            site = args.get("site")
            url = self._resolver.url_for_site(str(site), self._profiles.get()) if site else None
            self._run(lambda b: b.new_tab(url))
            return ActionResult(True, f"Opened new tab{': ' + url if url else ''}.",
                                "Naya tab khol diya.", last_url=url or "")
        if act == "close":
            return ActionResult(True, self._run(lambda b: b.close_tab()), "Tab band kar diya.")
        if act == "close_all":
            if not confirmed:
                return ActionResult(False, "Close all tabs? Say yes/haan to confirm.",
                                    needs_confirm="Kya main saare tabs band kar doon?")
            return ActionResult(True, self._run(lambda b: b.close_all_tabs()), "Saare tabs band kar diye.")
        if act == "next":
            return ActionResult(True, self._run(lambda b: b.next_tab()), "Agla tab.")
        if act == "prev":
            return ActionResult(True, self._run(lambda b: b.prev_tab()), "Pichla tab.")
        if act == "switch":
            idx = int(args.get("index", 1))
            return ActionResult(True, self._run(lambda b: b.switch_tab_n(idx)), f"Tab {idx} khol diya.")
        raise ActionError(f"Unknown tab action '{act}'.")

    def _screenshot(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        path = self._cfg.browser.screenshots_dir / dt.datetime.now().strftime("shot_%Y%m%d_%H%M%S.png")
        saved = self._run(lambda b: b.screenshot(path))
        return ActionResult(True, f"Screenshot saved: {saved}", "Screenshot save ho gaya.")

    def _read_page(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        text = self._run(lambda b: b.extract_text(1200))
        if not text:
            return ActionResult(True, "The page has no readable text.", "Page khali hai.")
        snippet = text[:450] + ("..." if len(text) > 450 else "")
        return ActionResult(True, snippet, snippet[:240])

    def _summarize_page(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        text = self._run(lambda b: b.extract_text(3500))
        if not text:
            return ActionResult(True, "Nothing to summarize.", "Is page par text nahi hai.")
        if self._llm is not None:
            summary = self._llm.summarize(text)
            if summary:
                return ActionResult(True, summary, summary[:250])
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        fallback = " ".join(sentences[:3])[:400] or text[:300]
        return ActionResult(True, fallback, fallback[:220])

    def _video_control(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        act = str(args.get("action", "play")).lower()
        sec = int(args.get("seconds", 10))
        if act == "seek" and str(args.get("direction", "forward")).lower() in ("back", "backward", "peeche"):
            sec = -abs(sec)
        res = self._run(lambda b: b.video_control(act, sec))
        return ActionResult(True, f"Video: {res}.", f"Video {res}.")

    def _set_volume(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        if platform.system() != "Windows":
            raise ActionError("Volume control is currently supported on Windows.")
        user32 = ctypes.windll.user32
        mode = str(args.get("mode", "")).lower()
        if mode in ("mute", "unmute"):
            user32.keybd_event(0xAD, 0, 0, 0)
            user32.keybd_event(0xAD, 0, 2, 0)
            return ActionResult(True, "Toggled mute.", "Awaaz mute/unmute kar di.")
        if mode in ("up", "awaaz badhao", "badhao"):
            for _ in range(5):
                user32.keybd_event(0xAF, 0, 0, 0)
                user32.keybd_event(0xAF, 0, 2, 0)
            return ActionResult(True, "Volume increased.", "Awaaz badha di.")
        if mode in ("down", "awaaz kam karo", "kam karo"):
            for _ in range(5):
                user32.keybd_event(0xAE, 0, 0, 0)
                user32.keybd_event(0xAE, 0, 2, 0)
            return ActionResult(True, "Volume decreased.", "Awaaz kam kar di.")
        if "level" in args:
            lvl = max(0, min(100, int(args["level"])))
            for _ in range(50):
                user32.keybd_event(0xAE, 0, 0, 0)
                user32.keybd_event(0xAE, 0, 2, 0)
            for _ in range(lvl // 2):
                user32.keybd_event(0xAF, 0, 0, 0)
                user32.keybd_event(0xAF, 0, 2, 0)
            return ActionResult(True, f"Volume set to ~{lvl}%.", f"Volume {lvl} percent set kar diya.")
        raise ActionError("Specify volume up, down, mute, or a percentage.")

    def _open_app(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        name = str(args.get("name", "")).strip().lower()
        allowed = self._profiles.get().allowed_apps
        if name not in allowed:
            raise ActionError(f"App '{name}' is not in profile.json allowed_apps.")
        exe = allowed[name]
        subprocess.Popen([exe], shell=False)  # noqa: S603 - strictly allowlisted
        return ActionResult(True, f"Launched {name}.", f"{name} khol diya.")

    def _open_folder(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        name = str(args.get("name", "")).strip()
        prof = self._profiles.get()
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = BASE_DIR / name
        resolved = candidate.resolve()
        roots = [Path(p).resolve() for p in prof.allowed_folders]
        if not any(resolved == r or r in resolved.parents for r in roots):
            raise ActionError(f"Folder '{name}' is outside profile.json allowed_folders.")
        if not resolved.is_dir():
            raise ActionError(f"Folder does not exist: {resolved}")
        if hasattr(os, "startfile"):
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        else:
            cmd = "open" if platform.system() == "Darwin" else "xdg-open"
            subprocess.Popen([cmd, str(resolved)], shell=False)  # noqa: S603
        return ActionResult(True, f"Opened folder {resolved}.", "Folder khol diya.")

    def _set_timer(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        amount = int(args.get("amount", 0))
        unit = str(args.get("unit", "seconds")).lower()
        if amount <= 0:
            raise ActionError("Timer duration must be positive.")
        secs = amount * 60 if unit.startswith("min") else amount
        msg = f"Timer finished ({amount} {unit})!"
        t = threading.Timer(secs, lambda: self._timer_cb(msg))
        t.daemon = True
        t.start()
        self._timers.append(t)
        return ActionResult(True, f"Timer set for {amount} {unit}.",
                            f"{amount} {unit} ka timer laga diya.")

    def _take_note(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        text = str(args.get("text", "")).strip()
        if not text:
            raise ActionError("Note text is empty.")
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        self._cfg.notes_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cfg.notes_path.open("a", encoding="utf-8") as fh:
            fh.write(f"- [{ts}] {text}\n")
        return ActionResult(True, f"Note saved: {text}", "Note save kar liya.")

    def _tell_time(self, args: dict[str, Any], confirmed: bool) -> ActionResult:
        now = dt.datetime.now()
        if args.get("kind") == "date":
            msg = now.strftime("Today is %A, %d %B %Y.")
            return ActionResult(True, msg, f"Aaj {now.strftime('%d %B %Y')} hai.")
        msg = now.strftime("Current time is %I:%M %p.")
        return ActionResult(True, msg, f"Abhi {now.strftime('%I:%M %p')} baje hain.")


# =============================================================================
# 10. TIER-2 OLLAMA PLANNER, TIER-3 CLARIFIER & COMMAND ROUTER
# =============================================================================
def validate_plan(raw_obj: Any, max_steps: int = 6) -> ExecutionPlan:
    """Strictly validate Tier-2 LLM JSON against TOOL_SPEC_MAP and step limit."""
    if not isinstance(raw_obj, Mapping):
        raise ActionError("LLM output must be a JSON object.")
    steps_raw = raw_obj.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ActionError("LLM plan must contain a non-empty 'steps' list.")
    if len(steps_raw) > max_steps:
        raise ActionError(f"Plan exceeds maximum of {max_steps} steps.")
    steps: list[PlanStep] = []
    for item in steps_raw:
        if not isinstance(item, Mapping):
            raise ActionError("Each plan step must be an object.")
        tool = item.get("tool")
        if not isinstance(tool, str) or tool not in TOOL_SPEC_MAP:
            raise ActionError(f"Unknown or disallowed tool '{tool}'.")
        spec = TOOL_SPEC_MAP[tool]
        args = item.get("args", {})
        if not isinstance(args, Mapping):
            raise ActionError(f"Arguments for '{tool}' must be an object.")
        for req in spec.required_args:
            if req not in args or args[req] in ("", None):
                raise ActionError(f"Missing required arg '{req}' for '{tool}'.")
        for k, v in args.items():
            expected = spec.arg_types.get(k)
            if expected is not None and not isinstance(v, expected):
                raise ActionError(f"Invalid type for arg '{k}' in '{tool}'.")
        if tool == "open_site":
            site_str = str(args.get("site", "")).strip()
            if "://" in site_str or re.match(r"^[a-z][a-z0-9+.-]*:", site_str, re.I):
                ensure_http_url(site_str)
        steps.append(PlanStep(tool, dict(args)))
    say_text = str(raw_obj.get("say", ""))[:200]
    return ExecutionPlan(tuple(steps), say_text=say_text, source="tier2")


class OllamaPlanner:
    """Tier-2 local LLM planner using stdlib urllib only (degrades gracefully if offline)."""

    def __init__(self, cfg: LLMConfig, logger: logging.Logger) -> None:
        self._cfg = cfg
        self._log = logger
        self._model: Optional[str] = None
        self._warned_offline = False
        self._last_probe: float = -1e9

    def _http_json(self, path: str, payload: Optional[dict[str, Any]] = None,
                   timeout_s: Optional[float] = None) -> Any:
        url = self._cfg.base_url.rstrip("/") + path
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"} if body else {})
        with urllib.request.urlopen(req, timeout=timeout_s or self._cfg.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def detect_model(self, force: bool = False) -> Optional[str]:
        """Return an installed Ollama model or None (caches unreachable probes)."""
        if not self._cfg.enabled:
            return None
        if self._model is not None:
            return self._model
        now = time.monotonic()
        if not force and (now - self._last_probe) < self._cfg.probe_cooldown_s:
            return None
        self._last_probe = now
        try:
            data = self._http_json("/api/tags", timeout_s=self._cfg.probe_timeout_s)
            installed = [str(m.get("name", "")) for m in data.get("models", [])]
            for pref in self._cfg.preferred_models:
                if pref in installed:
                    self._model = pref
                    return pref
            if installed:
                self._model = installed[0]
                return installed[0]
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        return None

    def plan(self, utterance: str, profile: UserProfile, history: Sequence[dict[str, str]],
             snapshot: Optional[dict[str, Any]] = None,
             snapshot_fn: Optional[Callable[[], Optional[dict[str, Any]]]] = None) -> Optional[ExecutionPlan]:
        """Ask Ollama for a strict JSON ExecutionPlan; fetches snapshot lazily only if ready."""
        if not self._cfg.enabled:
            return None
        model = self.detect_model()
        if model is None:
            if not self._warned_offline:
                self._warned_offline = True
                self._log.warning("Ollama is not running at %s; using Tier-1 only.", self._cfg.base_url)
            return None
        if snapshot is None and snapshot_fn is not None:
            snapshot = snapshot_fn()
        schemas = [{"tool": t.name, "desc": t.description, "required": list(t.required_args)}
                   for t in TOOL_SPECS]
        system = (
            "You are Batu, an offline desktop & browser voice planner. "
            "Output STRICT JSON only matching: {\"steps\":[{\"tool\":\"...\",\"args\":{}}],\"say\":\"...\"}. "
            f"Max {self._cfg.max_steps} steps. Only use provided tools. Never output code. "
            f"Tools: {json.dumps(schemas)}")
        user_ctx = {
            "utterance": utterance,
            "user_name": profile.user_name,
            "favorite_sites": list(profile.favorite_sites),
            "allowed_apps": list(profile.allowed_apps),
            "page": snapshot or {},
            "recent_turns": list(history)[-self._cfg.history_turns:],
        }
        try:
            resp = self._http_json("/api/chat", {
                "model": model,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(user_ctx, ensure_ascii=False)},
                ],
            })
            content = str(resp.get("message", {}).get("content", "")).strip()
            return validate_plan(json.loads(content), max_steps=self._cfg.max_steps)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, ActionError) as exc:
            self._log.info("Ollama Tier-2 skipped: %s", exc)
            return None

    def summarize(self, page_text: str) -> Optional[str]:
        """Summarize page text via Ollama if available."""
        model = self._model or self.detect_model()
        if model is None:
            return None
        try:
            resp = self._http_json("/api/chat", {
                "model": model, "stream": False, "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": "Summarize in 2 short sentences."},
                    {"role": "user", "content": page_text[:3000]},
                ],
            })
            return str(resp.get("message", {}).get("content", "")).strip() or None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None


    def answer(self, question: str) -> Optional[str]:
        """Answer a short general question via local Ollama if available."""
        model = self.detect_model()
        if model is None:
            return None
        try:
            resp = self._http_json("/api/chat", {
                "model": model, "stream": False, "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": "Answer clearly in 2 short sentences (English or Hinglish)."},
                    {"role": "user", "content": question[:500]},
                ],
            })
            return str(resp.get("message", {}).get("content", "")).strip() or None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None


_MACRO_PATTERNS: tuple["re.Pattern[str]", ...] = (
    re.compile(r"^(?:when|if) i say ['\"]?(?P<trig>.+?)['\"]? (?:do|run|open|search) (?P<cmd>.+)$", re.I),
    re.compile(r"^(?:learn that|remember that|remember) ['\"]?(?P<trig>.+?)['\"]? means (?P<cmd>.+)$", re.I),
    re.compile(r"^train ['\"]?(?P<trig>.+?)['\"]? as (?P<cmd>.+)$", re.I),
    re.compile(r"^(?:jab|jb) (?:me|main) ['\"]?(?P<trig>.+?)['\"]? bol(?:un|u|oon) to (?P<cmd>.+?)(?: karo| samjho)?$", re.I),
)
_CORR_EN_RE = re.compile(r"^no[, ]+i (?:said|meant) (?P<cmd>.+)$", re.I)
_CORR_HI_RE = re.compile(
    r"^(?:nahi|galat samjha)[, ]+(?:me|mai|main)ne (?P<cmd>.+?) bola(?: tha)?$", re.I)
_SPLIT_COMPOUND_RE = re.compile(r"\s+(?:and then|uske baad|after that|then|and|aur|fir|phir)\s+", re.I)
_CONV_PREFIX_RE = re.compile(
    r"^(?:(?:hey |hi |hello )?batu[, ]+|can you please |could you please |would you please |"
    r"please help me(?: to)? |i want you to |i would like to |i want to |i wanna |"
    r"can you |could you |just |kindly |please |zara |mujhe )+"
)
_CONV_SUFFIX_RE = re.compile(r"(?:\s+(?:please|right now|for me|zara))+$")
_YES_SET = frozenset(("yes", "yeah", "yup", "haan", "ha", "han", "ji", "ok", "theek hai"))
_NO_SET = frozenset(("no", "nope", "nahi", "na", "mat karo", "cancel"))
_CONTEXT_AGAIN = frozenset(("again", "repeat", "dobara", "phir se", "fir se", "same"))
_CONTEXT_PRONOUN = re.compile(r"\b(?:it|that|wahi|pichla)\b", re.I)
_NL_PROTOTYPES: tuple[tuple[str, str, Mapping[str, Any]], ...] = (
    ("scroll down page", "scroll", {"direction": "down"}),
    ("scroll up page", "scroll", {"direction": "up"}),
    ("scroll to top of page", "scroll", {"direction": "top"}),
    ("scroll to bottom of page", "scroll", {"direction": "bottom"}),
    ("go to previous page", "back", {}),
    ("go to next page", "forward", {}),
    ("reload this page", "reload", {}),
    ("open fresh tab", "tabs", {"action": "new"}),
    ("close this window", "tabs", {"action": "close"}),
    ("switch to next tab", "tabs", {"action": "next"}),
    ("switch to previous tab", "tabs", {"action": "prev"}),
    ("turn volume up", "set_volume", {"mode": "up"}),
    ("make sound louder", "set_volume", {"mode": "up"}),
    ("turn volume down", "set_volume", {"mode": "down"}),
    ("make sound quieter", "set_volume", {"mode": "down"}),
    ("mute sound audio", "set_volume", {"mode": "mute"}),
    ("what is on this screen", "read_page", {}),
    ("explain this page", "summarize_page", {}),
    ("tell me the time", "tell_time", {"kind": "time"}),
    ("what is today date", "tell_time", {"kind": "date"}),
)


def _strip_conversational(norm: str) -> str:
    """Strip polite conversational framing and normalize Hindi wish suffixes cleanly."""
    t = _CONV_PREFIX_RE.sub("", norm).strip()
    t = _CONV_SUFFIX_RE.sub("", t).strip()
    t = re.sub(r"^(.+?) dekhna hai$", r"play \1", t)
    t = re.sub(r"^(.+?) sunna hai$", r"play \1", t)
    t = re.sub(r"^(.+?) kholna hai$", r"\1 kholo", t)
    return t.strip()


class RouteOutcome(NamedTuple):
    """Result from CommandRouter.route()."""
    kind: str  # plan | reply | clarify | empty
    plan: Optional[ExecutionPlan] = None
    message: str = ""


class CommandRouter:
    """Routes utterances through corrections, macros, context, Tier 1, Tier 2, and Tier 3."""

    def __init__(self, parser: IntentParser, profiles: ProfileStore,
                 llm: Optional[OllamaPlanner], logger: logging.Logger) -> None:
        self._parser = parser
        self._profiles = profiles
        self._llm = llm
        self._log = logger
        self._last_heard: str = ""
        self._last_plan: Optional[ExecutionPlan] = None
        self._last_target: str = ""
        self._pending_clarify: Optional[ExecutionPlan] = None
        self._history: deque[dict[str, str]] = deque(maxlen=10)
        self._clarify_candidates: tuple[str, ...] = parser.clarify_phrases()

    def record_turn(self, user_text: str, assistant_text: str,
                    last_target: str = "") -> None:
        """Remember recent conversation turn and last target for context references."""
        self._history.append({"user": user_text, "assistant": assistant_text})
        if last_target:
            self._last_target = last_target

    def _split_segments(self, norm: str) -> list[str]:
        """Split compound utterances safely without splitting search/type/question bodies."""
        if re.match(r"^(?:type|likho|search for|google|khojo|dhundo|take a note|note likho|"
                    r"what is|who is|how to|why is|explain|tell me about)\b", norm):
            return [norm]
        return [s.strip() for s in _SPLIT_COMPOUND_RE.split(norm) if s.strip()]

    def _compile_natural_segment(self, seg: str, prof: UserProfile) -> Optional[Intent]:
        """Tier-1.5 natural-language rules & prototype matcher for non-keyword speech."""
        s = _strip_conversational(seg)
        if not s:
            return None
        if s != seg:
            direct = self._parser.parse_normalized(s, raw=seg)
            if direct is not None:
                return direct
        nl_rules: tuple[tuple[str, str, dict[str, Any]], ...] = (
            (r"^(?:go|move|slide|bring|take)(?: the page| me)? (?:all the way )?(?P<direction>down|up)(?: (?P<amount>a bit|slightly|little))?$", "scroll", {}),
            (r"^(?:turn |make |set )?(?:the )?(?:volume|sound|audio|awaaz|awaz)(?: level)? (?P<mode>up|higher|louder|tez|zyada)$", "set_volume", {"mode": "up"}),
            (r"^(?:turn |make |set )?(?:the )?(?:volume|sound|audio|awaaz|awaz)(?: level)? (?P<mode>down|lower|quieter|kam)$", "set_volume", {"mode": "down"}),
            (r"^(?:louder|make it louder|increase volume|awaaz tez karo|sound badhao)$", "set_volume", {"mode": "up"}),
            (r"^(?:quieter|make it quieter|decrease volume|reduce volume|sound kam karo)$", "set_volume", {"mode": "down"}),
            (r"^(?:turn off|silence|disable) (?:the )?(?:sound|volume|audio|awaaz)$", "set_volume", {"mode": "mute"}),
            (r"^(?:previous|last) (?:website|site)$", "back", {}),
            (r"^(?:close|shut) (?:this |current )?(?:window|page)$", "tabs", {"action": "close"}),
            (r"^(?:open )?(?:another|fresh) tab$", "tabs", {"action": "new"}),
            (r"^(?:what is|what's) (?:on )?(?:this )?(?:page|screen)(?: right now)?$", "read_page", {}),
            (r"^(?:click|tap|hit|press|select|choose) (?:the )?(?P<ordinal>first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)(?: one| result| link| video| button)?$", "click_nth", {"role": "result"}),
            (r"^(?:tap|select|choose) (?P<text>.+)$", "click_text", {}),
        )
        for rx_s, tool, fixed in nl_rules:
            m = re.fullmatch(rx_s, s)
            if m:
                slots = dict(fixed)
                for k, v in m.groupdict().items():
                    if v and v.strip():
                        slots[k] = v.strip()
                return Intent(f"nl_{tool}", tool, slots, 0.85, seg)
        # Prototype bank (only safe for concise parameterless utterances)
        if len(s.split()) <= 6:
            try:
                from rapidfuzz import fuzz, process
                protos = [p[0] for p in _NL_PROTOTYPES]
                best = process.extractOne(s, protos, scorer=fuzz.token_sort_ratio, score_cutoff=76.0)
                if best is not None:
                    _phrase, score, idx = best
                    _, tool, fixed = _NL_PROTOTYPES[idx]
                    return Intent(f"proto_{tool}", tool, dict(fixed), float(score) / 100.0, seg)
            except Exception:
                pass
        return None

    def _compile_tier1(self, text: str, prof: UserProfile, allow_nl: bool = True) -> Optional[ExecutionPlan]:
        norm = normalize_hinglish(text, prof.aliases)
        if not norm:
            return None
        if norm in prof.macros:
            return self._compile_tier1(prof.macros[norm], prof, allow_nl=allow_nl)
        if norm in _CONTEXT_AGAIN and self._last_plan is not None:
            return ExecutionPlan(self._last_plan.steps, "Dobara chala raha hoon.", source="context")
        if self._last_target and _CONTEXT_PRONOUN.search(norm) and not re.search(r"\b(?:that|this) (?:channel|video|link|result)\b", norm):
            norm = _CONTEXT_PRONOUN.sub(self._last_target, norm)
        parts = self._split_segments(norm)
        lead_m = re.match(r"^(open|go to|launch|visit|navigate to)\s+.+$", parts[0]) if len(parts) > 1 else None
        trail_m = re.match(r"^.+?\s+(kholo|chalao|band karo)$", parts[-1]) if len(parts) > 1 else None
        steps: list[PlanStep] = []
        for idx, part in enumerate(parts):
            intent = (self._parser.parse_normalized(part, raw=text)
                      if (idx == 0 and len(parts) == 1) else self._parser.parse(part, prof.aliases))
            if intent is None and lead_m is not None:
                intent = self._parser.parse(f"{lead_m.group(1)} {part}", prof.aliases)
            if intent is None and trail_m is not None:
                intent = self._parser.parse(f"{part} {trail_m.group(1)}", prof.aliases)
            if intent is None and allow_nl:
                intent = self._compile_natural_segment(part, prof)
            if intent is None:
                return None
            steps.append(PlanStep(intent.tool, intent.slots))
        if not steps:
            return None
        plan = ExecutionPlan(tuple(steps), source="tier1")
        self._last_plan = plan
        return plan

    def route_alternatives(self, alternatives: Sequence[str],
                           snapshot: Optional[dict[str, Any]] = None,
                           snapshot_fn: Optional[Callable[[], Optional[dict[str, Any]]]] = None) -> tuple[RouteOutcome, str]:
        """Try primary transcript first; if it misses Tier-1/1.5, rescue using N-best alternatives."""
        if not alternatives:
            return RouteOutcome("empty"), ""
        primary = alternatives[0].strip()
        prof = self._profiles.get()
        if (self._pending_clarify is not None
                or primary.lower() in prof.corrections
                or any(rx.match(primary) for rx in _MACRO_PATTERNS + (_CORR_EN_RE, _CORR_HI_RE))):
            return self.route(primary, snapshot=snapshot, snapshot_fn=snapshot_fn), primary
        plan = self._compile_tier1(primary, prof)
        if plan is not None:
            self._last_heard = primary.lower()
            return RouteOutcome("plan", plan), primary
        for alt in alternatives[1:]:
            alt_clean = alt.strip()
            if not alt_clean:
                continue
            alt_plan = self._compile_tier1(alt_clean, prof)
            if alt_plan is not None:
                self._last_heard = alt_clean.lower()
                return RouteOutcome("plan", alt_plan), alt_clean
        return self.route(primary, snapshot=snapshot, snapshot_fn=snapshot_fn), primary

    def route(self, raw_text: str, snapshot: Optional[dict[str, Any]] = None,
              snapshot_fn: Optional[Callable[[], Optional[dict[str, Any]]]] = None) -> RouteOutcome:
        """Route one utterance through corrections, macros, context, Tier 1/1.5, Tier 2, and Tier 3."""
        prof = self._profiles.get()
        cleaned = raw_text.strip()
        if not cleaned:
            return RouteOutcome("empty")

        if self._pending_clarify is not None:
            low = normalize_hinglish(cleaned)
            pending, self._pending_clarify = self._pending_clarify, None
            if low in _YES_SET:
                self._last_plan = pending
                return RouteOutcome("plan", pending)
            if low in _NO_SET:
                return RouteOutcome("reply", message="Theek hai, cancel kar diya.")

        low_raw = cleaned.lower()
        if low_raw in prof.corrections:
            cleaned = prof.corrections[low_raw]

        # Voice macro / training creation
        for rx in _MACRO_PATTERNS:
            m = rx.match(cleaned) or rx.match(normalize_hinglish(cleaned))
            if m:
                trig = normalize_hinglish(m.group("trig"))
                cmd = m.group("cmd").strip()
                self._profiles.add_macro(trig, cmd)
                return RouteOutcome("reply", message=f"Theek hai, '{trig}' train kar diya ({cmd}).")

        # Voice correction memory
        for rx in (_CORR_EN_RE, _CORR_HI_RE):
            m = rx.match(cleaned) or rx.match(normalize_hinglish(cleaned))
            if m:
                intended = m.group("cmd").strip()
                if self._last_heard:
                    self._profiles.add_correction(self._last_heard, intended)
                plan = self._compile_tier1(intended, prof)
                if plan is not None:
                    return RouteOutcome("plan", plan)
                return RouteOutcome("reply", message=f"Samajh gaya, '{intended}' yaad rakh liya.")

        self._last_heard = low_raw

        # Tier 1 + Tier 1.5: deterministic & natural Hinglish/English/Devanagari intents
        plan = self._compile_tier1(cleaned, prof)
        if plan is not None:
            return RouteOutcome("plan", plan)

        # Tier 2: Ollama local LLM planner fallback (snapshot fetched lazily inside)
        if self._llm is not None:
            llm_plan = self._llm.plan(cleaned, prof, list(self._history), snapshot, snapshot_fn)
            if llm_plan is not None:
                self._last_plan = llm_plan
                return RouteOutcome("plan", llm_plan)

        # Tier 3: low-confidence fuzzy guess using cached representative phrases
        norm = normalize_hinglish(cleaned, prof.aliases)
        if self._clarify_candidates:
            try:
                from rapidfuzz import fuzz, process
                best = process.extractOne(norm, self._clarify_candidates, scorer=fuzz.ratio, score_cutoff=55.0)
            except Exception:
                best = None
            if best is not None:
                guess_phrase = best[0]
                guess_plan = self._compile_tier1(guess_phrase, prof)
                if guess_plan is not None:
                    self._pending_clarify = guess_plan
                    return RouteOutcome("clarify", message=f"Kya aap '{guess_phrase}' bol rahe the?")

        return RouteOutcome("reply", message=f'Not understood: "{raw_text}" (say "help" for commands)')


# =============================================================================
# 11. OFFLINE TTS FEEDBACK & AGENT ORCHESTRATOR
# =============================================================================
class TTSFeedback:
    """Offline TTS speaker worker supporting instant stop/barge-in."""

    def __init__(self, cfg: TTSConfig, profiles: ProfileStore, bus: EventBus,
                 logger: logging.Logger,
                 on_spoken: Optional[Callable[[str, bool], None]] = None) -> None:
        self._cfg = cfg
        self._profiles = profiles
        self._bus = bus
        self._log = logger
        self._on_spoken = on_spoken
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=16)
        self._thread: Optional[threading.Thread] = None
        self._engine: Any = None
        self._sapi: Any = None
        self._piper = shutil.which(cfg.piper_bin) if cfg.enabled else None

    @property
    def enabled(self) -> bool:
        """Return True if offline TTS output is enabled."""
        return self._cfg.enabled

    def start(self) -> None:
        """Start TTS speaker thread if enabled."""
        if not self._cfg.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._thread.start()

    def speak(self, text: str) -> None:
        """Queue a short spoken confirmation."""
        if not self._cfg.enabled or not text.strip():
            return
        msg = text.strip()
        if self._on_spoken is not None:
            self._on_spoken(msg, True)
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        self._queue.put(msg)

    def stop_speaking(self) -> None:
        """Interrupt active speech immediately (barge-in)."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
        if self._sapi is not None:
            try:
                self._sapi.Speak("", 2)  # SVSFPurgeBeforeSpeak
            except Exception:
                pass

    def close(self) -> None:
        """Stop TTS worker cleanly."""
        self.stop_speaking()
        t = self._thread
        if t is None:
            return
        self._queue.put(_STOP)
        t.join(timeout=3)
        self._thread = None

    def _init_backend(self) -> None:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
        if importlib.util.find_spec("pyttsx3") is not None:
            try:
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty("rate", self._cfg.rate)
                pref = self._profiles.get().tts_voice.lower()
                for v in eng.getProperty("voices") or []:
                    label = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                    if (pref and pref in label) or (not pref and ("hindi" in label or "hi-in" in label or "kalpana" in label or "hemant" in label)):
                        eng.setProperty("voice", v.id)
                        break
                self._engine = eng
                return
            except Exception as exc:
                self._log.debug("pyttsx3 init failed: %s", exc)
        if platform.system() == "Windows" and importlib.util.find_spec("win32com") is not None:
            try:
                import win32com.client
                self._sapi = win32com.client.Dispatch("SAPI.SpVoice")
                self._sapi.Rate = 1
            except Exception as exc:
                self._log.debug("SAPI init failed: %s", exc)

    def _run(self) -> None:
        self._init_backend()
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            self._bus.set_state(AgentState.SPEAKING)
            try:
                if self._engine is not None:
                    self._engine.say(item)
                    self._engine.runAndWait()
                elif self._sapi is not None:
                    self._sapi.Speak(item, 0)
            except Exception as exc:
                self._log.debug("TTS speak error: %s", exc)
            finally:
                if self._on_spoken is not None:
                    self._on_spoken(item, False)
                self._bus.set_state(AgentState.LISTENING)


_BARGE_STOP = frozenset(("stop", "ruko", "band karo", "cancel"))
_BATU_WAKE_ALIASES = "batu|badoo|badu|bato|batto|baatu|bhatu"


def _save_debug_utterance(utt: SpeechUtterance, tr: TranscriptResult) -> None:
    """Save WAV + JSON metadata for --debug-audio."""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    stem = dt.datetime.now().strftime("utt_%Y%m%d_%H%M%S_%f")[:-3]
    wav_path = DEBUG_DIR / f"{stem}.wav"
    meta_path = DEBUG_DIR / f"{stem}.json"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(utt.pcm_16k)
    meta_path.write_text(json.dumps({
        "text": tr.text, "language": tr.language, "confidence": round(tr.confidence, 3),
        "duration_ms": round(utt.duration_ms, 1), "filtered_reason": tr.filtered_reason,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def _beep() -> None:
    """80 ms tone: shorter than VAD min_speech_ms, so it is not taken as a command."""
    try:
        import numpy as np
        import sounddevice as sd
        t = np.arange(int(16000 * 0.08)) / 16000.0
        sd.play((0.15 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), 16000)
    except Exception:
        pass


class VoiceAgent:
    """Decoupled worker pipeline: Audio -> VAD -> STT -> Router -> Executor -> Feedback."""

    def __init__(self, cfg: AgentConfig, profiles: ProfileStore, bus: EventBus,
                 router: CommandRouter, registry: ActionRegistry,
                 browser: Optional[BrowserService], tts: TTSFeedback,
                 stop_event: threading.Event, logger: logging.Logger,
                 notify: Callable[[str], None] = say) -> None:
        self._cfg = cfg
        self._profiles = profiles
        self._bus = bus
        self._router = router
        self._registry = registry
        self._browser = browser
        self._tts = tts
        self._stop = stop_event
        self._log = logger
        self._notify = notify
        self._paused = False
        self._wake_active = cfg.wake_word is None
        self._pending_confirm_step: Optional[PlanStep] = None
        self._pending_slot: Optional[str] = None
        self._plan_cancel = threading.Event()
        self._epoch = 0
        self._epoch_lock = threading.Lock()
        self._routing = threading.Event()
        self._plan_queue: "queue.Queue[Any]" = queue.Queue()
        self._exec_thread: Optional[threading.Thread] = None
        self._tts_guard_lock = threading.Lock()
        self._last_tts_norm: str = ""
        self._tts_guard_until: float = 0.0
        self._active_segmenter: Optional[SpeechSegmenter] = None

    def note_tts_activity(self, text: str, starting: bool) -> None:
        """Track recently spoken TTS phrase and reset VAD buffer after playback ends."""
        if not self._tts.enabled:
            return
        with self._tts_guard_lock:
            self._last_tts_norm = normalize_hinglish(text)
            tail = max(2.2, len(text) * 0.08 + 1.2) if starting else 0.75
            self._tts_guard_until = time.monotonic() + tail
        if not starting and self._active_segmenter is not None:
            self._active_segmenter.reset()

    def _is_tts_echo(self, norm: str, conf: float = 1.0) -> bool:
        if not self._tts.enabled or not norm or norm in _BARGE_STOP:
            return False
        with self._tts_guard_lock:
            last_norm, guard_until = self._last_tts_norm, self._tts_guard_until
        speaking_now = self._bus.state == AgentState.SPEAKING or time.monotonic() <= guard_until
        if not speaking_now:
            return False
        if conf < 0.85:
            return True
        if not last_norm:
            return False
        try:
            from rapidfuzz import fuzz
            return float(fuzz.ratio(norm, last_norm)) >= 62.0
        except Exception:
            return norm == last_norm

    def _speak(self, text: str) -> None:
        if not text.strip():
            return
        self.note_tts_activity(text, True)
        self._tts.speak(text)

    def _start_executor(self) -> None:
        if self._exec_thread is None:
            self._exec_thread = threading.Thread(target=self._exec_loop, name="executor-worker", daemon=True)
            self._exec_thread.start()

    def _exec_loop(self) -> None:
        while not self._stop.is_set():
            item = self._plan_queue.get()
            if item is _STOP:
                break
            raw_text, plan, done_evt, epoch = item
            try:
                self._plan_cancel.clear()
                if epoch != self._epoch:
                    continue
                self._bus.set_state(AgentState.ACTING)
                last_target = ""
                for step in plan.steps:
                    if self._stop.is_set() or self._plan_cancel.is_set():
                        break
                    t0 = time.perf_counter()
                    res = self._registry.dispatch(step, confirmed=False)
                    self._log.info("Timing: action %s %.2fs", step.tool, time.perf_counter() - t0)
                    if res.needs_confirm:
                        self._pending_confirm_step = step
                        self._notify(res.message)
                        self._speak(res.needs_confirm)
                        break
                    if res.needs_slot:
                        self._pending_slot = res.needs_slot
                        self._notify(res.message)
                        self._speak(res.speak or res.message)
                        break
                    if res.pause_delta is not None:
                        self._paused = res.pause_delta
                    self._notify(res.message if res.ok else f"Sorry: {res.message}")
                    if res.ok and (res.speak or res.message):
                        self._speak(res.speak or res.message)
                    elif not res.ok and res.speak:
                        self._speak(res.speak)
                    last_target = res.last_target or last_target
                    self._bus.emit("step_done", {"tool": step.tool, "ok": res.ok})
                    if res.should_exit:
                        self._stop.set()
                        break
                self._router.record_turn(raw_text, plan.say_text or last_target, last_target)
                self._bus.set_state(AgentState.PAUSED if self._paused else AgentState.LISTENING)
            finally:
                if done_evt is not None:
                    done_evt.set()

    def _cancel_running(self) -> None:
        self._plan_cancel.set()
        self._tts.stop_speaking()
        with self._tts_guard_lock:
            self._tts_guard_until = 0.0
        while True:
            try:
                queued = self._plan_queue.get_nowait()
            except queue.Empty:
                break
            if queued is not _STOP and len(queued) >= 3 and queued[2] is not None:
                queued[2].set()

    def _interrupt(self) -> None:
        """Cancel the current thought/action and forget pending questions."""
        with self._epoch_lock:
            self._epoch += 1
            self._pending_confirm_step = None
            self._pending_slot = None
            self._cancel_running()

    def _lazy_snapshot(self) -> Optional[dict[str, Any]]:
        if self._browser is None:
            return None
        try:
            return self._browser.submit(lambda b: b.snapshot(), timeout=3.0)
        except Exception:
            return None

    def handle_text(self, text: str, lang: str = "en", conf: float = 1.0,
                    show_heard: bool = True, wait_exec: bool = False,
                    alternatives: tuple[str, ...] = ()) -> None:
        """Process one transcribed or typed command (with echo filtering & N-best rescue)."""
        norm = normalize_hinglish(text)
        if show_heard and self._is_tts_echo(norm, conf):
            self._log.debug("Suppressed TTS self-echo: %s", text)
            return
        with self._tts_guard_lock:
            speaking_win = (self._tts.enabled
                            and (self._bus.state == AgentState.SPEAKING or time.monotonic() <= self._tts_guard_until))
        # During TTS playback + reverb tail, never log/trigger non-command speaker bleed
        if show_heard and speaking_win and norm not in _BARGE_STOP:
            probe_plan = self._router._compile_tier1(text, self._profiles.get(), allow_nl=False)
            if probe_plan is None:
                self._log.debug("Ignored unparsed speaker bleed during TTS: %s", text)
                return
        if show_heard:
            self._notify(f'Heard: "{text}" [{lang}, {conf:.2f}]')

        # Instant barge-in cancellation
        if norm in _BARGE_STOP and self._bus.state in (AgentState.ACTING, AgentState.SPEAKING):
            self._cancel_running()
            self._notify("Stopped.")
            return

        # Pending missing-slot reply (e.g. "Which channel should I open?")
        if self._pending_slot is not None:
            slot_tool, self._pending_slot = self._pending_slot, None
            if norm in _NO_SET or norm in _BARGE_STOP:
                self._notify("Cancelled.")
                self._speak("Theek hai.")
                return
            cleaned_slot = _strip_conversational(norm) or text.strip()
            slot_plan = ExecutionPlan((PlanStep(slot_tool, {"name": cleaned_slot}),), source="slot")
            self._start_executor()
            done_evt = threading.Event() if wait_exec else None
            self._plan_queue.put((text, slot_plan, done_evt, self._epoch))
            if done_evt is not None:
                done_evt.wait(timeout=45.0)
            return

        # Pending destructive confirmation
        if self._pending_confirm_step is not None:
            step, self._pending_confirm_step = self._pending_confirm_step, None
            if norm in _YES_SET:
                res = self._registry.dispatch(step, confirmed=True)
                self._notify(res.message if res.ok else f"Sorry: {res.message}")
                self._speak(res.speak or res.message)
                return
            self._notify("Cancelled.")
            self._speak("Theek hai, cancel kar diya.")
            return

        # Optional wake word check (off by default)
        if self._cfg.wake_word:
            wake = self._cfg.wake_word.lower()
            wake_alt = _BATU_WAKE_ALIASES if wake == "batu" else re.escape(wake)
            if not self._wake_active:
                m = re.match(rf"^(?:hello |hi |hey )?(?:{wake_alt})(?:\s+(?P<rest>.+))?$", norm)
                if not m:
                    return
                self._wake_active = True
                rest = (m.group("rest") or "").strip()
                if not rest:
                    self._notify(f"{self._cfg.wake_word} active.")
                    self._speak("Haan, boliye.")
                    return
                text = rest
                alternatives = (rest,)

        # Pause / resume gating
        if self._paused:
            if norm in ("resume", "chalu karo", "shuru karo", "wake up"):
                self._paused = False
                self._bus.set_state(AgentState.LISTENING)
                self._notify("Resumed listening.")
                self._speak("Theek hai, main sun raha hoon.")
            return

        self._bus.set_state(AgentState.THINKING)
        epoch = self._epoch
        started = time.perf_counter()
        if len(alternatives) > 1:
            outcome, chosen = self._router.route_alternatives(alternatives, snapshot_fn=self._lazy_snapshot)
            if chosen and chosen != text:
                self._log.debug("N-best alt matched: '%s' -> '%s'", text, chosen)
                text = chosen
        else:
            outcome = self._router.route(text, snapshot_fn=self._lazy_snapshot)

        self._log.info("Timing: routing %.2fs", time.perf_counter() - started)
        if epoch != self._epoch:
            self._bus.set_state(AgentState.LISTENING)
            return  # user said stop while we were thinking
        if outcome.kind == "plan" and outcome.plan is not None:
            self._start_executor()
            done_evt = threading.Event() if wait_exec else None
            with self._epoch_lock:
                if epoch != self._epoch:
                    return
                self._plan_queue.put((text, outcome.plan, done_evt, epoch))
            if done_evt is not None:
                done_evt.wait(timeout=45.0)
        elif outcome.kind in ("reply", "clarify"):
            self._notify(outcome.message)
            # Only speak clarifications / macro / training confirmations; never echo "Not understood" garbage back into the mic
            if not outcome.message.startswith("Not understood"):
                self._speak(outcome.message)
            self._bus.set_state(AgentState.PAUSED if self._paused else AgentState.LISTENING)

    def run_voice(self, audio: AudioCapture, segmenter: SpeechSegmenter,
                  stt: SpeechRecognizer) -> None:
        """Run concurrent VAD producer + STT worker + router consumer."""
        utt_queue: "queue.Queue[Any]" = queue.Queue(maxsize=8)
        text_queue: "queue.Queue[Any]" = queue.Queue(maxsize=8)
        stt_errors = [0]
        self._active_segmenter = segmenter
        prof = self._profiles.get()
        lang_pref = prof.preferred_language if self._cfg.stt.language == "auto" else self._cfg.stt.language

        def _vad_worker() -> None:
            try:
                for frame in audio.blocks(self._stop):
                    utt = segmenter.accept_frame(frame)
                    if utt is not None:
                        if utt_queue.full():
                            try:
                                utt_queue.get_nowait()
                            except queue.Empty:
                                pass
                        utt_queue.put(utt)
            except AudioDeviceError as exc:
                utt_queue.put(exc)
            finally:
                utt_queue.put(_STOP)

        def _stt_worker() -> None:
            while not self._stop.is_set():
                try:
                    item = utt_queue.get(timeout=15.0)
                except queue.Empty:
                    unload_fn = getattr(stt, "maybe_unload", None)
                    if callable(unload_fn):
                        unload_fn()
                    continue
                if item is _STOP:
                    break
                if isinstance(item, AudioDeviceError):
                    self._log.error("Audio failure: %s", item)
                    say_error(str(item))
                    self._stop.set()
                    break
                p = self._profiles.get()
                hotwords = " ".join(
                    [p.assistant_name] + list(p.favorite_sites) + list(p.aliases))
                prompt = f"Hello {p.assistant_name}. " + ", ".join(list(p.favorite_sites) + list(p.macros))
                try:
                    _beep()
                    say("Samajh raha hoon...")
                    t0 = time.perf_counter()
                    tr = stt.transcribe(item.pcm_16k, lang_pref, prompt=prompt, hotwords=hotwords)
                    self._log.info("Timing: STT %.2fs", time.perf_counter() - t0)
                    stt_errors[0] = 0
                    if self._cfg.debug_audio:
                        _save_debug_utterance(item, tr)
                    if tr.filtered_reason:
                        self._log.debug("Filtered STT (%s): %s", tr.filtered_reason, tr.text)
                        continue
                    audio.adapt_speech_gain(float(item.peak) * 0.35, item.peak)
                    if tr.text:
                        busy = (self._routing.is_set() or not text_queue.empty()
                                or self._bus.state in (AgentState.ACTING, AgentState.SPEAKING))
                        if busy and normalize_hinglish(tr.text) in _BARGE_STOP:
                            while not text_queue.empty():
                                try:
                                    text_queue.get_nowait()
                                except queue.Empty:
                                    break
                            self._interrupt()
                            self._notify("Stopped.")
                        else:
                            try:
                                text_queue.put_nowait(tr)
                            except queue.Full:
                                self._log.warning("Command queue full; dropped: %s", tr.text)
                except SpeechError as exc:
                    stt_errors[0] += 1
                    self._log.warning("STT error %d/%d: %s", stt_errors[0],
                                      self._cfg.stt.max_consecutive_errors, exc)
                    if stt_errors[0] >= self._cfg.stt.max_consecutive_errors:
                        say_error(f"STT failed {stt_errors[0]} times; stopping.")
                        self._stop.set()
                        break

        def _router_worker() -> None:
            while not self._stop.is_set():
                try:
                    tr = text_queue.get(timeout=0.3)
                except queue.Empty:
                    continue
                self._routing.set()
                try:
                    self.handle_text(tr.text, tr.language, tr.confidence,
                                     show_heard=True, alternatives=tr.alternatives)
                except Exception:
                    self._log.exception("Command failed: %s", tr.text)
                finally:
                    self._routing.clear()

        self._start_executor()
        self._bus.set_state(AgentState.LISTENING)
        self._notify('Listening... say "help" (or "madad") for commands.')
        router_t = threading.Thread(target=_router_worker, name="router-worker", daemon=True)
        router_t.start()
        vad_t = threading.Thread(target=_vad_worker, name="vad-worker", daemon=True)
        stt_t = threading.Thread(target=_stt_worker, name="stt-worker", daemon=True)
        vad_t.start()
        stt_t.start()
        while not self._stop.is_set():
            time.sleep(0.2)
        vad_t.join(timeout=2)
        stt_t.join(timeout=2)
        router_t.join(timeout=2)

    def run_text(self, read_line: Callable[[], str]) -> None:
        """Interactive text mode (no microphone, no STT)."""
        self._start_executor()
        self._notify('Text mode ready ("help" lists commands, "exit" quits).')
        while not self._stop.is_set():
            try:
                line = read_line()
            except EOFError:
                break
            if line.strip():
                self.handle_text(line, show_heard=False, wait_exec=True)

    def execute_and_capture(self, line: str) -> list[str]:
        """Run one text command synchronously and capture its user-visible output lines cleanly."""
        if not hasattr(self, "_capture_lock"):
            self._capture_lock = threading.Lock()
        captured: list[str] = []
        with self._capture_lock:
            prev_notify = self._notify
            def _cap(msg: str) -> None:
                captured.append(msg)
                prev_notify(msg)
            self._notify = _cap
            try:
                self.handle_text(line, show_heard=False, wait_exec=True)
            finally:
                self._notify = prev_notify
        return captured

    def stop(self) -> None:
        """Signal executor shutdown."""
        self._cancel_running()
        if self._exec_thread is not None:
            self._plan_queue.put(_STOP)
            self._exec_thread.join(timeout=3)
            self._exec_thread = None


# =============================================================================
# 11.5 OPTIMIZED MULTI-BRAVE POOL, QUOTA ROTATION, PLAN CACHE & GROQ STT
# =============================================================================
def _extra_intent_specs() -> list[IntentSpec]:
    """High-priority Tier-1 intents for multi-tab, multi-Brave sessions, and API quota."""
    defs: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], dict[str, Any], str], ...] = (
        ("api_quota_status", "api_quota",
         (r"^(?:quota|api\s+(?:quota|status|usage|limit)|check\s+(?:api\s+)?quota|show\s+(?:api\s+)?quota)$",),
         ("quota", "api quota", "api status", "check quota"),
         {"action": "status"}, "API quota: quota | set gemini key <KEY> | set groq key <KEY>"),
        ("api_cache_clear", "api_quota",
         (r"^clear\s+(?:plan\s+)?cache$",),
         ("clear cache", "clear plan cache"),
         {"action": "clear_cache"}, ""),
        ("browser_session_list", "browser_session",
         (r"^(?:list|show)\s+(?:all\s+)?(?:browsers|brave(?:\s+windows|\s+sessions)?)|(?:browsers|brave)\s+dikhao$",),
         ("list browsers", "show browsers", "list brave windows"),
         {"action": "list"}, "Browsers: new brave [name] | open brave tor | switch browser <name> | list browsers"),
        ("browser_session_new", "browser_session",
         (
             r"^(?:new|open|launch|start)\s+(?P<mode>brave\s+tor|tor\s+brave|brave-tor|private\s+brave|brave(?:\s+browser)?|chromium)(?:\s+(?:window|session|profile|for|named))?(?:\s+(?P<target>[a-z0-9_-]{1,30}))?$",
             r"^naya\s+(?P<mode>brave\s+tor|tor\s+brave|brave|chromium)(?:\s+(?P<target>[a-z0-9_-]{1,30}))?\s+kholo$",
         ),
         ("open brave", "open brave tor", "new brave", "open chromium"),
         {"action": "new"}, ""),
        ("browser_session_switch", "browser_session",
         (
             r"^(?:switch(?:\s+to)?|go\s+to|focus)\s+(?:brave|browser)(?:\s+(?:window|session|profile))?\s+(?P<target>.+)$",
             r"^(?P<target>.+?)\s+(?:brave|browser)\s+(?:pe|par|me)\s+jao$",
         ),
         (),
         {"action": "switch"}, ""),
        ("browser_session_close", "browser_session",
         (
             r"^close\s+(?:the\s+)?(?:brave|browser)(?:\s+(?:window|session|profile))?(?:\s+(?P<target>.+))?$",
             r"^(?:(?P<target>.+?)\s+)?(?:brave|browser)\s+band\s+karo$",
         ),
         ("close browser", "close brave"),
         {"action": "close"}, ""),
        ("open_tabs_batch", "open_tabs",
         (
             r"^(?:open|launch|visit)\s+(?P<sites>.+?)\s+in\s+(?:new\s+|separate\s+)?tabs$",
             r"^naya\s+tabs\s+me(?:in)?\s+(?P<sites>.+?)\s+kholo$",
         ),
         (),
         {}, "Multi-tab: open youtube, github and gmail in new tabs | list tabs | switch to <name> tab"),
        ("tabs_list", "tabs",
         (r"^(?:list|show)\s+(?:all\s+|open\s+)?tabs?$|^tabs\s+dikhao$",),
         ("list tabs", "show tabs", "show open tabs"),
         {"action": "list"}, ""),
        ("tabs_switch_target", "tabs",
         (
             r"^(?:switch\s+(?:to\s+)?|go\s+to\s+)(?!(?:next|previous|prev|agla|pichla|last|first)\s+tab$)(?!tab\s+\d+$)(?P<target>.+?)\s+tab$",
             r"^(?!(?:agla|pichla|next|previous|prev|new|naya)\s+tab\b)(?P<target>.+?)\s+tab\s+(?:pe|par|me)\s+jao$",
         ),
         (),
         {"action": "switch"}, ""),
        ("tabs_close_target", "tabs",
         (
             r"^close\s+(?:the\s+)?(?!(?:all|this|current|active)\s+tabs?$)(?P<target>.+?)\s+tab$",
             r"^(?!(?:all|saare|sare|sab|this|current|ye)\s+tabs?\s+band\s+karo$)(?P<target>.+?)\s+tab\s+band\s+karo$",
         ),
         (),
         {"action": "close"}, ""),
    )
    out: list[IntentSpec] = []
    for name, tool, pats, phrases, fixed, help_text in defs:
        out.append(IntentSpec(
            name=name,
            tool=tool,
            patterns=tuple(re.compile(p) for p in pats),
            phrases=phrases,
            fixed_args=MappingProxyType(fixed),
            help_text=help_text,
        ))
    return out


def find_brave_executable() -> Optional[Path]:
    """Locate installed Brave browser binary across Windows/macOS/Linux without external tools."""
    candidates: list[Path] = []
    if platform.system() == "Windows":
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = os.environ.get(env_var)
            if root:
                candidates.append(Path(root) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe")
    elif platform.system() == "Darwin":
        candidates.append(Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"))
    else:
        for name in ("brave-browser", "brave"):
            hit = shutil.which(name)
            if hit:
                candidates.append(Path(hit))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _urlopen_smart(url_or_req: Any, timeout: float) -> Any:
    """Bypass ambient system proxies on loopback addresses (Ollama, Brave CDP, local servers)."""
    full_url = url_or_req.full_url if isinstance(url_or_req, urllib.request.Request) else str(url_or_req)
    host = (urlparse(full_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url_or_req, timeout=timeout)
    return urllib.request.urlopen(url_or_req, timeout=timeout)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cleanup_brave_handles(ctrl: Any) -> None:
    """Release Playwright CDP connection and gracefully shut down owned Brave process tree."""
    cdp = getattr(ctrl, "_cdp_browser", None)
    graceful_sent = False
    if cdp is not None:
        try:
            ctx = cdp.contexts[0] if getattr(cdp, "contexts", None) else None
            if ctx is not None:
                sess = cdp.new_browser_cdp_session()
                sess.send("Browser.close")
                graceful_sent = True
        except Exception:
            pass
        try:
            cdp.close()
        except Exception:
            pass
        ctrl._cdp_browser = None
    proc = getattr(ctrl, "_brave_proc", None)
    if proc is not None:
        try:
            if proc.poll() is None:
                if graceful_sent:
                    try:
                        proc.wait(timeout=2.5)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None:
                    if platform.system() == "Windows":
                        subprocess.run(
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4.0,
                        )
                    else:
                        proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
        except Exception:
            pass
        ctrl._brave_proc = None


def _launch_brave_cdp_into(ctrl: Any, kwargs: Mapping[str, Any]) -> Any:
    """Spawn an isolated Brave (--tor optional) instance cleanly and attach Playwright via CDP."""
    _cleanup_brave_handles(ctrl)
    exe = find_brave_executable()
    if exe is None:
        raise BrowserError("Brave browser not found. Install Brave or pass --browser chromium.")
    mode = getattr(ctrl, "_session_mode", "brave")
    profile_dir = Path(kwargs.get("user_data_dir") or BRAVE_PROFILES_DIR / "default")
    profile_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()
    headless = bool(kwargs.get("headless", False))
    cmd = [
        str(exe),
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={port}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--metrics-recording-only",
        "--disable-component-update",
        "--no-pings",
    ]
    if mode == "brave-tor":
        cmd.append("--tor")
    if headless and mode != "brave-tor":
        cmd.append("--headless=new")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise BrowserError(f"Failed to start Brave: {exc}") from exc

    endpoint = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 12.0
    ws_url = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise BrowserError(f"Brave exited unexpectedly (code {proc.returncode}).")
        try:
            with _urlopen_smart(f"{endpoint}/json/version", 0.6) as resp:
                if resp.status == 200:
                    ver = json.loads(resp.read().decode("utf-8", errors="replace"))
                    ws_url = str(ver.get("webSocketDebuggerUrl") or endpoint)
                    break
        except Exception:
            time.sleep(0.15)
    if not ws_url:
        _cleanup_brave_handles(type("_Tmp", (), {"_brave_proc": proc})())
        raise BrowserError("Timed out waiting for Brave remote debugging port.")

    try:
        cdp_browser = ctrl._pw.chromium.connect_over_cdp(ws_url, timeout=12000)
        ctx = cdp_browser.contexts[0] if cdp_browser.contexts else cdp_browser.new_context()
        if not ctx.pages:
            ctx.new_page()
    except Exception as exc:
        _cleanup_brave_handles(type("_Tmp", (), {"_brave_proc": proc})())
        raise BrowserError(f"Could not attach Playwright to Brave: {exc}") from exc

    ctrl._cdp_browser = cdp_browser
    ctrl._brave_proc = proc
    return ctx


def parse_tor_status_text(text: str) -> tuple[bool, str]:
    """Classify Brave Tor new-tab banner status truthfully."""
    low = (text or "").lower()
    if "connected" in low and "disconnected" not in low:
        return True, "Connected"
    m = re.search(r"tor\s+is\s+connecting[^\n]*", text or "", re.I)
    if m:
        return False, m.group(0).strip()
    if "disconnected" in low:
        return False, "Disconnected"
    return False, "Connecting..."


def _check_tor_ready(b: Any, wait_s: float = 12.0) -> str:
    """Poll brave://newtab/ up to wait_s cleanly to report genuine Tor circuit status."""
    try:
        page = b._page()
    except Exception:
        return "Tor initializing"
    deadline = time.monotonic() + max(1.0, wait_s)
    last_status = "Connecting..."
    while time.monotonic() < deadline:
        try:
            body = page.locator("body").inner_text(timeout=1500)
            ok, last_status = parse_tor_status_text(body)
            if ok:
                return "Tor connected"
        except Exception:
            pass
        time.sleep(0.6)
    return f"Tor status: {last_status}"


def _browser_list_tabs(b: Any) -> list[dict[str, Any]]:
    ctx = b._require_context()
    live = b._live_pages(ctx)
    cur_page = b._page()
    rows: list[dict[str, Any]] = []
    for idx, p in enumerate(live, start=1):
        try:
            url = p.url or ""
        except Exception:
            url = ""
        try:
            title = (p.title() or "").strip()
        except Exception:
            title = ""
        rows.append({
            "index": idx,
            "active": (p is cur_page),
            "title": title,
            "url": url,
        })
    return rows


def _browser_find_tab_index(b: Any, target: str) -> int:
    tabs = _browser_list_tabs(b)
    if not tabs:
        raise BrowserError("No open tabs.")
    clean = target.strip().lower()
    if clean.isdigit():
        idx = int(clean)
        if 1 <= idx <= len(tabs):
            return idx
        raise BrowserError(f"Tab {idx} does not exist (1..{len(tabs)} open).")
    for t in tabs:
        hay = f"{t['title']} {t['url']}".lower()
        if clean in hay:
            return int(t["index"])
    try:
        from rapidfuzz import fuzz
        best = max(tabs, key=lambda t: max(
            fuzz.partial_ratio(clean, (t["title"] or "").lower()),
            fuzz.partial_ratio(clean, (t["url"] or "").lower()),
        ))
        score = max(
            fuzz.partial_ratio(clean, (best["title"] or "").lower()),
            fuzz.partial_ratio(clean, (best["url"] or "").lower()),
        )
        if score >= 70.0:
            return int(best["index"])
    except Exception:
        pass
    raise ElementNotFound(f"No open tab matches '{target}'.")


def _browser_open_many_tabs(b: Any, urls: list[str]) -> list[tuple[int, str]]:
    ctx = b._require_context()
    cur_page = b._page()
    cur_url = str(cur_page.url or "").lower()
    reuse_first = cur_url in ("", "about:blank", "chrome://newtab/", "brave://newtab/")
    pages: list[tuple[Any, str]] = []
    for i, url in enumerate(urls):
        safe_url = ensure_http_url(url)
        page = cur_page if (i == 0 and reuse_first) else b._open_page()
        pages.append((page, safe_url))
    for page, safe_url in pages:
        try:
            page.goto(safe_url, wait_until="domcontentloaded", timeout=12000)
        except Exception:
            pass
    live = b._live_pages(ctx)
    results: list[tuple[int, str]] = []
    for page, _ in pages:
        idx = (live.index(page) + 1) if page in live else len(live)
        results.append((idx, str(page.url or "")))
    if results:
        b.switch_tab_n(results[-1][0])
    return results


class BrowserPoolService:
    """Lazy-started multi-Brave / Brave-Tor / Chromium session pool (0 MB idle until first web action)."""

    def __init__(self, base_cfg: BrowserConfig, pool_cfg: BrowserPoolConfig, logger: logging.Logger) -> None:
        self._base_cfg = base_cfg
        self._pool_cfg = pool_cfg
        self._log = logger
        self._lock = threading.RLock()
        self._sessions: dict[str, BrowserService] = {}
        self._active_name: Optional[str] = None
        self._seq = 0

    def default_mode(self) -> str:
        """Resolve effective default mode ('brave', 'brave-tor', or 'chromium')."""
        mode = (self._pool_cfg.mode or "auto").lower().strip()
        if mode == "auto":
            if self._base_cfg.headless:
                return "chromium"
            return "brave" if find_brave_executable() is not None else "chromium"
        return mode

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._sessions)

    def start(self) -> None:
        """Eagerly launch the default browser session (called only if --no-lazy-browser)."""
        with self._lock:
            if not self._sessions:
                self.open_session("default", mode=self.default_mode())

    def open_session(self, name: Optional[str] = None, mode: Optional[str] = None) -> tuple[str, str, str]:
        """Launch or focus a named browser session with isolated profile directory."""
        with self._lock:
            actual_mode = (mode or self.default_mode()).lower().strip()
            if actual_mode in ("brave", "brave-tor") and find_brave_executable() is None:
                if mode is None:
                    actual_mode = "chromium"
                else:
                    raise BrowserError("Brave browser executable not found; install Brave or use --browser chromium.")
            if name:
                slug = re.sub(r"[^a-z0-9_-]", "-", name.lower()).strip("-") or "default"
            elif actual_mode == "brave-tor" and "tor" not in self._sessions:
                slug = "tor"
            elif not self._sessions:
                slug = "default"
            else:
                self._seq += 1
                slug = f"{actual_mode.replace('-', '_')}_{len(self._sessions) + self._seq}"
            if slug in self._sessions:
                self._active_name = slug
                svc = self._sessions[slug]
                return slug, svc.mode, "Focused existing session"
            if len(self._sessions) >= self._pool_cfg.max_browsers:
                raise BrowserError(
                    f"Browser limit ({self._pool_cfg.max_browsers}) reached; close one first (`close browser`).")
            prof_dir = (self._base_cfg.profile_dir if slug == "default" and actual_mode == "chromium"
                        else self._pool_cfg.brave_profiles_dir / slug)
            ses_cfg = replace(self._base_cfg, profile_dir=prof_dir)
            svc = BrowserService(ses_cfg, self._log, mode=actual_mode, name=slug)
            svc.start()
            self._sessions[slug] = svc
            self._active_name = slug
            note = ""
            if actual_mode == "brave-tor":
                try:
                    note = svc.submit(lambda b: _check_tor_ready(b, wait_s=min(self._pool_cfg.tor_wait_s, 10.0)))
                except Exception:
                    note = "Tor initializing"
            return slug, actual_mode, note

    def switch_session(self, target: str) -> tuple[str, str, str]:
        """Switch active focus to another open browser session by name or 1-based index."""
        with self._lock:
            if not self._sessions:
                raise BrowserError("No browser windows open.")
            names = list(self._sessions)
            clean = target.strip().lower()
            chosen: Optional[str] = None
            if clean.isdigit():
                idx = int(clean)
                if 1 <= idx <= len(names):
                    chosen = names[idx - 1]
            else:
                for n in names:
                    if clean == n or clean in n:
                        chosen = n
                        break
            if chosen is None:
                raise BrowserError(f"No open browser matches '{target}'. Active: {', '.join(names)}")
            self._active_name = chosen
            svc = self._sessions[chosen]
        url = svc.submit(lambda b: (_bring_front(b), b.current_url())[1])
        return chosen, svc.mode, url

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all live browser sessions with mode, tab count, and active URL."""
        with self._lock:
            items = list(self._sessions.items())
            active = self._active_name
        rows: list[dict[str, Any]] = []
        for idx, (name, svc) in enumerate(items, start=1):
            try:
                tabs, url = svc.submit(lambda b: (len(_browser_list_tabs(b)), b.current_url()), timeout=4.0)
            except Exception:
                tabs, url = 0, ""
            rows.append({
                "index": idx, "name": name, "mode": svc.mode,
                "active": name == active, "tabs": tabs, "url": url,
            })
        return rows

    def close_session(self, target: Optional[str] = None) -> str:
        """Close the specified (or active) browser session and reclaim its RAM immediately."""
        with self._lock:
            if not self._sessions:
                raise BrowserError("No browser window is open.")
            chosen = self._active_name
            if target:
                clean = target.strip().lower()
                if clean.isdigit():
                    idx = int(clean)
                    names = list(self._sessions)
                    if 1 <= idx <= len(names):
                        chosen = names[idx - 1]
                else:
                    for n in self._sessions:
                        if clean == n or clean in n:
                            chosen = n
                            break
                    else:
                        raise BrowserError(f"No open browser matches '{target}'.")
            if chosen is None or chosen not in self._sessions:
                raise BrowserError("No active browser session found.")
            svc = self._sessions.pop(chosen)
            if self._active_name == chosen:
                self._active_name = next(iter(self._sessions), None)
        svc.stop()
        return chosen

    def submit(self, fn: Callable[[BrowserController], T], timeout: Optional[float] = None) -> T:
        """Execute fn on the active session (lazily starting default browser on first use)."""
        with self._lock:
            if self._active_name is None or self._active_name not in self._sessions:
                self.open_session("default", mode=self.default_mode())
            assert self._active_name is not None
            svc = self._sessions[self._active_name]
        return svc.submit(fn, timeout=timeout)

    def stop(self) -> None:
        """Terminate all open browser sessions cleanly."""
        with self._lock:
            services = list(self._sessions.values())
            self._sessions.clear()
            self._active_name = None
        for svc in services:
            svc.stop()


def _bring_front(b: Any) -> None:
    try:
        b._page().bring_to_front()
    except Exception:
        pass


class APIKeyStore:
    """Thread-safe key store merging .env, env vars, and data/api_keys.json (never logs raw keys)."""

    _ENV_VARS: Mapping[str, tuple[str, ...]] = MappingProxyType({
        "gemini": ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY"),
        "groq": ("GROQ_API_KEY", "GROQ_API_KEYS"),
    })

    def __init__(self, path: Optional[Path] = API_KEYS_PATH,
                 env: Optional[Mapping[str, str]] = None,
                 dotenv_path: Optional[Path] = ENV_PATH) -> None:
        self._path = path
        self._env = env if env is not None else os.environ
        self._dotenv_path = dotenv_path if env is None else None
        self._dotenv_mtime: int = -1
        self._dotenv_cache: dict[str, str] = {}
        self._lock = threading.RLock()
        self._stored: dict[str, list[str]] = {"gemini": [], "groq": []}
        self._load()

    def _dotenv_map(self) -> dict[str, str]:
        if self._dotenv_path is None:
            return {}
        try:
            st = self._dotenv_path.stat()
            if st.st_mtime_ns != self._dotenv_mtime:
                self._dotenv_cache = load_env_map(self._dotenv_path)
                self._dotenv_mtime = st.st_mtime_ns
        except OSError:
            self._dotenv_cache = {}
            self._dotenv_mtime = -1
        return self._dotenv_cache

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for prov in ("gemini", "groq"):
                    vals = raw.get(prov, [])
                    if isinstance(vals, list):
                        self._stored[prov] = [str(v).strip() for v in vals if _clean_env_val(str(v))]
        except Exception:
            pass

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._stored, indent=2), encoding="utf-8")
        tmp.replace(self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def get_keys(self, provider: str) -> tuple[str, ...]:
        """Return deduplicated API keys for provider from storage, OS env, and .env file."""
        prov = provider.lower().strip()
        if prov not in self._stored:
            return ()
        with self._lock:
            ordered: list[str] = []
            seen: set[str] = set()
            dotenv = self._dotenv_map()
            for k in self._stored[prov]:
                clean = _clean_env_val(k)
                if clean and clean not in seen:
                    seen.add(clean)
                    ordered.append(clean)
            for src in (self._env, dotenv):
                for var in self._ENV_VARS.get(prov, ()):
                    val = src.get(var, "")
                    for part in re.split(r"[\s,;]+", val):
                        clean = _clean_env_val(part)
                        if clean and clean not in seen:
                            seen.add(clean)
                            ordered.append(clean)
            return tuple(ordered)

    def add_key(self, provider: str, key: str, replace_all: bool = False) -> int:
        """Persist a new API key safely for provider and return total key count."""
        prov = provider.lower().strip()
        if prov not in ("gemini", "groq"):
            raise ActionError(f"Unsupported API provider '{provider}' (use gemini or groq).")
        clean = _clean_env_val(key)
        if not clean:
            raise ActionError("API key cannot be empty.")
        with self._lock:
            if replace_all:
                self._stored[prov] = [clean]
            elif clean not in self._stored[prov]:
                self._stored[prov].append(clean)
            self._save()
        return len(self.get_keys(prov))

    def has_any(self, provider: Optional[str] = None) -> bool:
        if provider:
            return bool(self.get_keys(provider))
        return bool(self.get_keys("gemini") or self.get_keys("groq"))


@dataclass(frozen=True)
class KeySlot:
    """Selected API key + non-secret tracking identifier."""
    provider: str
    key: str
    key_id: str
    masked: str


class QuotaRotator:
    """Persistent daily & rolling 60s RPM quota guard + 429 cooldown rotator."""

    def __init__(self, keys: APIKeyStore, path: Optional[Path] = QUOTA_STATE_PATH,
                 daily_limit: int = 1500, cooldown_s: float = 65.0,
                 date_fn: Optional[Callable[[], str]] = None,
                 time_fn: Optional[Callable[[], float]] = None,
                 rpm_limit: int = 28) -> None:
        self._keys = keys
        self._path = path
        self._daily_limit = max(1, int(daily_limit))
        self._rpm_limit = max(1, int(rpm_limit))
        self._cooldown_s = max(1.0, float(cooldown_s))
        self._date_fn = date_fn or (lambda: dt.date.today().isoformat())
        self._time_fn = time_fn or time.time
        self._lock = threading.RLock()
        self._rpm_hits: dict[str, deque[float]] = {}
        self._state: dict[str, Any] = {"date": self._date_fn(), "counts": {}, "cooldowns": {}, "labels": {}}
        self._load()

    @staticmethod
    def _key_id(provider: str, key: str) -> str:
        digest = hashlib.sha256(f"{provider}:{key}".encode("utf-8")).hexdigest()[:10]
        return f"{provider}:{digest}"

    def _rollover_if_needed(self) -> bool:
        today = self._date_fn()
        if self._state.get("date") != today:
            self._state = {"date": today, "counts": {}, "cooldowns": {}, "labels": {}}
            return True
        return False

    def _prune_rpm(self, kid: str, now: float) -> deque[float]:
        q = self._rpm_hits.setdefault(kid, deque())
        cutoff = now - 60.0
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def _load(self) -> None:
        if self._path is not None and self._path.is_file():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._state.update({
                        "date": str(raw.get("date") or self._date_fn()),
                        "counts": dict(raw.get("counts") or {}),
                        "cooldowns": dict(raw.get("cooldowns") or {}),
                        "labels": dict(raw.get("labels") or {}),
                    })
            except Exception:
                pass
        if self._rollover_if_needed():
            self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def acquire_key(self, provider: str, exclude: Optional[set[str]] = None) -> Optional[KeySlot]:
        """Pick least-used eligible key under daily_limit, rpm_limit, and outside cooldown."""
        keys = self._keys.get_keys(provider)
        if not keys:
            return None
        with self._lock:
            changed = self._rollover_if_needed()
            now = self._time_fn()
            candidates: list[tuple[int, int, int, str, str]] = []
            for idx, k in enumerate(keys):
                kid = self._key_id(provider, k)
                if exclude and kid in exclude:
                    continue
                used = int(self._state["counts"].get(kid, 0))
                cd_until = float(self._state["cooldowns"].get(kid, 0.0))
                rpm_used = len(self._prune_rpm(kid, now))
                if used >= self._daily_limit or rpm_used >= self._rpm_limit or now < cd_until:
                    continue
                candidates.append((rpm_used, used, idx, kid, k))
            if changed:
                self._save()
            if not candidates:
                return None
            candidates.sort(key=lambda t: (t[0], t[1], t[2]))
            _, _, _, kid, raw_key = candidates[0]
            self._state["labels"][kid] = mask_secret(raw_key)
            return KeySlot(provider, raw_key, kid, mask_secret(raw_key))

    def rpm_wait_seconds(self, provider: str) -> float:
        """Return seconds until a key becomes eligible under the 60s RPM cap (0 if daily/all blocked)."""
        keys = self._keys.get_keys(provider)
        if not keys:
            return 0.0
        with self._lock:
            now = self._time_fn()
            waits: list[float] = []
            for k in keys:
                kid = self._key_id(provider, k)
                if int(self._state["counts"].get(kid, 0)) >= self._daily_limit:
                    continue
                cd_until = float(self._state["cooldowns"].get(kid, 0.0))
                if now < cd_until:
                    waits.append(cd_until - now)
                    continue
                q = self._prune_rpm(kid, now)
                if len(q) < self._rpm_limit:
                    return 0.0
                waits.append(max(0.1, (q[0] + 60.0) - now))
            return min(waits) if waits else 0.0

    def record_attempt(self, slot: KeySlot) -> None:
        """Increment daily request count and record timestamp in 60s rolling RPM window."""
        with self._lock:
            self._rollover_if_needed()
            now = self._time_fn()
            q = self._prune_rpm(slot.key_id, now)
            q.append(now)
            cur = int(self._state["counts"].get(slot.key_id, 0))
            self._state["counts"][slot.key_id] = cur + 1
            self._state["labels"][slot.key_id] = slot.masked
            self._save()

    def mark_rate_limited(self, slot: KeySlot, detail: str = "") -> None:
        """Place key on cooldown on HTTP 429, or mark daily-capped if upstream says daily limit."""
        low = detail.lower()
        with self._lock:
            self._rollover_if_needed()
            if any(tok in low for tok in ("daily", "per day", "per_day", "rpd", "quota exceeded for day")):
                self._state["counts"][slot.key_id] = max(
                    int(self._state["counts"].get(slot.key_id, 0)), self._daily_limit)
            else:
                self._state["cooldowns"][slot.key_id] = self._time_fn() + self._cooldown_s
            self._save()

    def mark_invalid_today(self, slot: KeySlot) -> None:
        """Disable rejected (401/invalid) key until next reset or explicit replacement."""
        with self._lock:
            self._rollover_if_needed()
            self._state["counts"][slot.key_id] = self._daily_limit
            self._save()

    def clear_key_cooldown(self, provider: str, key: str) -> None:
        with self._lock:
            kid = self._key_id(provider, key)
            self._state["cooldowns"].pop(kid, None)
            self._rpm_hits.pop(kid, None)
            if int(self._state["counts"].get(kid, 0)) >= self._daily_limit:
                self._state["counts"][kid] = 0
            self._save()

    def remaining_for(self, provider: str) -> int:
        keys = self._keys.get_keys(provider)
        if not keys:
            return 0
        with self._lock:
            self._rollover_if_needed()
            now = self._time_fn()
            rem = 0
            for k in keys:
                kid = self._key_id(provider, k)
                used = int(self._state["counts"].get(kid, 0))
                cd = float(self._state["cooldowns"].get(kid, 0.0))
                if used < self._daily_limit and now >= cd:
                    rem += (self._daily_limit - used)
            return rem

    def summary_lines(self) -> list[str]:
        """Human-readable per-provider RPM + daily quota summary (never exposes plaintext keys)."""
        with self._lock:
            self._rollover_if_needed()
            now = self._time_fn()
            today = self._state.get("date")
            lines = [f"API Quota ({today}, cap {self._rpm_limit}/min, {self._daily_limit}/key/day):"]
            for prov in ("gemini", "groq"):
                keys = self._keys.get_keys(prov)
                if not keys:
                    lines.append(f"  - {prov}: no keys configured (add to .env or `set {prov} key <KEY>`)")
                    continue
                total_used = 0
                total_rpm = 0
                details: list[str] = []
                for k in keys:
                    kid = self._key_id(prov, k)
                    used = int(self._state["counts"].get(kid, 0))
                    rpm_u = len(self._prune_rpm(kid, now))
                    cd = float(self._state["cooldowns"].get(kid, 0.0))
                    total_used += used
                    total_rpm += rpm_u
                    tag = ("cooldown" if now < cd else
                           ("rpm_wait" if rpm_u >= self._rpm_limit else
                            ("exhausted" if used >= self._daily_limit else "ready")))
                    details.append(f"{mask_secret(k)}={rpm_u}/{self._rpm_limit}rpm,{used}/{self._daily_limit}day({tag})")
                lines.append(
                    f"  - {prov}: {total_rpm}/{len(keys) * self._rpm_limit} rpm, "
                    f"{total_used}/{len(keys) * self._daily_limit} day [{', '.join(details)}]"
                )
            return lines


class PlanCache:
    """Disk-persisted bounded LRU cache for validated Tier-2 plans (reduces repeated API quota usage to 0)."""

    _NON_CACHEABLE_TOOLS = frozenset({"tell_time", "summarize_page", "read_page", "answer_question", "take_note"})

    def __init__(self, path: Optional[Path] = PLAN_CACHE_PATH, max_entries: int = 250) -> None:
        self._path = path
        self._max = max(10, int(max_entries))
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def make_key(utterance: str, domain: str = "*") -> str:
        return f"{domain.lower()}::{normalize_hinglish(utterance)}"

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            pass

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def get(self, utterance: str, domain: str = "*") -> Optional[ExecutionPlan]:
        norm = normalize_hinglish(utterance)
        if not norm:
            return None
        with self._lock:
            for k in (f"{domain.lower()}::{norm}", f"*::{norm}"):
                item = self._entries.pop(k, None)
                if item is not None:
                    self._entries[k] = item
                    try:
                        plan = validate_plan(item, max_steps=6)
                        return ExecutionPlan(plan.steps, plan.say_text, source="cache")
                    except VoiceAgentError:
                        del self._entries[k]
                        self._save()
            return None

    def put(self, utterance: str, plan: ExecutionPlan, domain: str = "*") -> None:
        norm = normalize_hinglish(utterance)
        if not norm or any(s.tool in self._NON_CACHEABLE_TOOLS for s in plan.steps):
            return
        key = f"*::{norm}" if domain in ("", "*") else f"{domain.lower()}::{norm}"
        payload = {
            "steps": [{"tool": s.tool, "args": dict(s.args)} for s in plan.steps],
            "say": plan.say_text,
        }
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = payload
            while len(self._entries) > self._max:
                oldest = next(iter(self._entries))
                del self._entries[oldest]
            self._save()

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._save()
            return count

    def size(self) -> int:
        with self._lock:
            return len(self._entries)


def _default_http_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout_s: float) -> tuple[int, str]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    merged_headers = {"User-Agent": "BatuVoiceAgent/1.0", **headers}
    req = urllib.request.Request(url, data=data, headers=merged_headers, method="POST")
    try:
        with _urlopen_smart(req, timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), err_body


class GroqWhisperSTT(SpeechRecognizer):
    """Cloud Groq Whisper STT (0 MB local model RAM, shares daily quota & key rotation)."""

    ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, api_cfg: APIConfig, stt_cfg: STTConfig, quota: QuotaRotator,
                 logger: logging.Logger,
                 post_raw: Optional[Callable[[str, bytes, dict[str, str], float], tuple[int, str]]] = None) -> None:
        self._api = api_cfg
        self._stt = stt_cfg
        self._quota = quota
        self._log = logger
        self._post_raw = post_raw or self._http_post_bytes
        self._prev_lang = "en"

    @staticmethod
    def _http_post_bytes(url: str, data: bytes, headers: dict[str, str], timeout_s: float) -> tuple[int, str]:
        req = urllib.request.Request(url, data=data, headers={"User-Agent": "BatuVoiceAgent/1.0", **headers}, method="POST")
        try:
            with _urlopen_smart(req, timeout_s) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read().decode("utf-8", errors="replace")

    @staticmethod
    def _encode_wav_multipart(pcm_16k: bytes, fields: list[tuple[str, str]]) -> tuple[bytes, str]:
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_16k)
        boundary = f"----BatuBoundary{uuid.uuid4().hex}"
        out = io.BytesIO()
        for k, v in fields:
            out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
        out.write(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        )
        out.write(wav_buf.getvalue())
        out.write(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        return out.getvalue(), f"multipart/form-data; boundary={boundary}"

    def transcribe(self, pcm_16k: bytes, language_pref: str,
                   prompt: str = "", hotwords: str = "") -> TranscriptResult:
        if not pcm_16k:
            return TranscriptResult("", self._prev_lang, 0.0, "empty")
        fields: list[tuple[str, str]] = [
            ("model", self._api.groq_stt_model),
            ("response_format", "verbose_json"),
            ("temperature", "0"),
        ]
        if language_pref in ("en", "hi"):
            fields.append(("language", language_pref))
        if prompt:
            fields.append(("prompt", prompt[:420]))
        body, ctype = self._encode_wav_multipart(pcm_16k, fields)
        tried: set[str] = set()
        last_err = ""
        while True:
            slot = self._quota.acquire_key("groq", exclude=tried)
            if slot is None:
                raise SpeechError(last_err or "Groq STT daily quota reached or no Groq API key configured.")
            tried.add(slot.key_id)
            self._quota.record_attempt(slot)
            try:
                status, raw = self._post_raw(
                    self.ENDPOINT, body,
                    {"Authorization": f"Bearer {slot.key}", "Content-Type": ctype},
                    self._api.timeout_s,
                )
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                raise SpeechError(f"Groq STT network error: {exc}") from exc
            if status == 200:
                data = json.loads(raw)
                text = str(data.get("text") or "").strip()
                raw_lang = str(data.get("language") or "").lower()
                lang = "hi" if ("hi" in raw_lang) else ("en" if "en" in raw_lang else self._prev_lang)
                if language_pref in ("en", "hi"):
                    lang = language_pref
                self._prev_lang = lang
                segs = [type("_S", (), {
                    "compression_ratio": float(s.get("compression_ratio", 0.0)),
                    "avg_logprob": float(s.get("avg_logprob", -0.2)),
                    "no_speech_prob": float(s.get("no_speech_prob", 0.0)),
                })() for s in (data.get("segments") or []) if isinstance(s, dict)]
                reason = is_hallucination(text, segs, self._stt)
                conf = 0.88 if not reason else 0.2
                return TranscriptResult(text, lang, conf, reason, (text,) if text else ())
            if status in (429, 403):
                self._quota.mark_rate_limited(slot, raw)
                last_err = f"Groq STT rate/quota limit (HTTP {status})"
                continue
            if status == 401:
                self._quota.mark_invalid_today(slot)
                last_err = "Groq API key rejected (HTTP 401)"
                continue
            raise SpeechError(f"Groq STT HTTP {status}: {raw[:160]}")

    def reset(self) -> None:
        pass


class LazyUnloadSTT(SpeechRecognizer):
    """Wraps a heavy local STT model and automatically frees RAM after idle silence."""

    def __init__(self, factory: Callable[[], SpeechRecognizer], idle_unload_s: float = 180.0,
                 logger: Optional[logging.Logger] = None) -> None:
        self._factory = factory
        self._idle_s = max(15.0, float(idle_unload_s))
        self._log = logger
        self._lock = threading.Lock()
        self._inner: Optional[SpeechRecognizer] = None
        self._last_used = 0.0

    def _get(self) -> SpeechRecognizer:
        if self._inner is None:
            self._inner = self._factory()
        self._last_used = time.monotonic()
        return self._inner

    def warm(self) -> None:
        """Load the model ahead of the first command."""
        try:
            with self._lock:
                self._get()
        except Exception as exc:
            if self._log is not None:
                self._log.warning("Model preload failed: %s", exc)

    def maybe_unload(self) -> bool:
        """Unload wrapped model weights if idle beyond idle_unload_s; returns True if unloaded."""
        with self._lock:
            if self._inner is not None and (time.monotonic() - self._last_used) >= self._idle_s:
                self._inner = None
                gc.collect()
                if self._log is not None:
                    self._log.info("Unloaded idle local STT model to save RAM.")
                return True
            return False

    def transcribe(self, pcm_16k: bytes, language_pref: str,
                   prompt: str = "", hotwords: str = "") -> TranscriptResult:
        with self._lock:
            rec = self._get()
            res = rec.transcribe(pcm_16k, language_pref, prompt=prompt, hotwords=hotwords)
            self._last_used = time.monotonic()
            return res

    def reset(self) -> None:
        with self._lock:
            if self._inner is not None:
                self._inner.reset()


class HybridPlanner:
    """Tier-2 planner & Q&A engine: PlanCache -> Gemini -> Groq -> Local Ollama / Local OpenAI server."""

    GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
    GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, llm_cfg: LLMConfig, api_cfg: APIConfig, keys: APIKeyStore,
                 quota: QuotaRotator, cache: PlanCache, logger: logging.Logger,
                 transport: Optional[Callable[[str, dict[str, Any], dict[str, str], float], tuple[int, str]]] = None,
                 sleep_fn: Optional[Callable[[float], None]] = None) -> None:
        self._llm = llm_cfg
        self._api = api_cfg
        self._keys = keys
        self._quota = quota
        self._cache = cache
        self._log = logger
        self._post = transport or _default_http_json
        self._sleep = sleep_fn or time.sleep
        self._offline = bool(api_cfg.offline_mode)
        self._cloud_down_until = 0.0
        self._last_probe = 0.0
        self._last_local_probe = 0.0
        self._ollama_model: Optional[str] = None
        self._local_openai: Optional[tuple[str, str]] = None
        self.last_status: str = ""
        self.last_backend: str = ""

    @property
    def offline_mode(self) -> bool:
        return self._offline

    def set_offline(self, flag: bool) -> None:
        self._offline = bool(flag)

    def _active_providers(self) -> tuple[str, ...]:
        if self._offline:
            return tuple(p for p in self._api.provider_order if p in ("ollama", "local_openai"))
        return self._api.provider_order

    def detect_model(self) -> Optional[str]:
        """Probe local Ollama cleanly (cached across probe_cooldown_s)."""
        if not self._llm.enabled:
            return None
        now = time.monotonic()
        if now - self._last_probe < self._llm.probe_cooldown_s:
            return self._ollama_model
        self._last_probe = now
        try:
            req = urllib.request.Request(f"{self._llm.base_url.rstrip('/')}/api/tags", method="GET")
            with _urlopen_smart(req, self._llm.probe_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            installed = [str(m.get("name", "")) for m in (data.get("models") or [])]
            for pref in self._llm.preferred_models:
                for inst in installed:
                    if inst == pref or inst.startswith(pref.split(":")[0]):
                        self._ollama_model = inst
                        return inst
            self._ollama_model = installed[0] if installed else None
            return self._ollama_model
        except Exception:
            self._ollama_model = None
            return None

    def detect_local_openai(self) -> Optional[tuple[str, str]]:
        """Probe local OpenAI-compatible offline servers (llama.cpp llama-server, LM Studio, Jan)."""
        if not self._llm.enabled:
            return None
        now = time.monotonic()
        if now - self._last_local_probe < self._llm.probe_cooldown_s:
            return self._local_openai
        self._last_local_probe = now
        urls: list[str] = []
        if ":11434" not in self._llm.base_url:
            urls.append(self._llm.base_url.rstrip("/"))
        urls.extend(u.rstrip("/") for u in self._llm.local_openai_urls if u.rstrip("/") not in urls)
        for base in urls:
            try:
                req = urllib.request.Request(f"{base}/v1/models", method="GET")
                with _urlopen_smart(req, min(self._llm.probe_timeout_s, 0.35)) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                models = data.get("data") or []
                model_id = str((models[0] or {}).get("id", "local-model")) if models else "local-model"
                self._local_openai = (base, model_id)
                return self._local_openai
            except Exception:
                continue
        self._local_openai = None
        return None

    def detect_any_local(self) -> Optional[str]:
        """Return label for whichever local offline LLM server is active."""
        ol = self.detect_model()
        if ol:
            return f"Ollama ({ol})"
        lo = self.detect_local_openai()
        if lo:
            return f"Local server {lo[0]} ({lo[1]})"
        return None

    def _has_remote_quota(self) -> bool:
        if self._offline:
            return False
        return any(self._quota.remaining_for(p) > 0 for p in ("gemini", "groq"))

    @staticmethod
    def _tool_guide() -> str:
        items = [f"{t.name}({', '.join(t.required_args)}): {t.description}" for t in TOOL_SPECS]
        return "\n".join(items)

    def _call_provider_json(self, provider: str, system_prompt: str,
                            user_prompt: str, want_json: bool = True) -> Optional[str]:
        if provider == "ollama":
            model = self.detect_model()
            if not model:
                return None
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_prompt}],
                "stream": False,
                "keep_alive": self._llm.keep_alive,
                "options": {"temperature": 0, "num_ctx": self._llm.num_ctx},
            }
            if want_json:
                payload["format"] = "json"
            try:
                status, raw = self._post(
                    f"{self._llm.base_url.rstrip('/')}/api/chat", payload,
                    {"Content-Type": "application/json"}, self._llm.timeout_s,
                )
                if status == 200:
                    self.last_backend = f"ollama:{model}"
                    self.last_status = ""
                    return str(json.loads(raw).get("message", {}).get("content", "")).strip()
            except Exception as exc:
                self._log.debug("Ollama call failed: %s", exc)
            return None

        if provider == "local_openai":
            hit = self.detect_local_openai()
            if hit is None:
                return None
            base_url, model_id = hit
            payload = {
                "model": model_id,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_prompt}],
                "temperature": 0.0,
            }
            if want_json:
                payload["response_format"] = {"type": "json_object"}
            try:
                status, raw = self._post(
                    f"{base_url}/v1/chat/completions", payload,
                    {"Content-Type": "application/json"}, self._llm.timeout_s,
                )
                if status == 400 and want_json and "response_format" in payload:
                    payload.pop("response_format", None)
                    status, raw = self._post(
                        f"{base_url}/v1/chat/completions", payload,
                        {"Content-Type": "application/json"}, self._llm.timeout_s,
                    )
                if status == 200:
                    choices = json.loads(raw).get("choices") or []
                    text = str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""
                    if text:
                        self.last_backend = f"local:{model_id}"
                        self.last_status = ""
                        return text
            except Exception as exc:
                self._log.debug("Local OpenAI server call failed: %s", exc)
            return None

        if time.monotonic() < self._cloud_down_until:
            self.last_status = "Cloud unreachable; using local only for now."
            return None
        tried: set[str] = set()
        waited_rpm = False
        while True:
            slot = self._quota.acquire_key(provider, exclude=tried)
            if slot is None:
                if not waited_rpm and not tried:
                    wait_s = self._quota.rpm_wait_seconds(provider)
                    if 0.0 < wait_s <= 4.0:
                        waited_rpm = True
                        self._sleep(wait_s + 0.05)
                        continue
                    if wait_s > 4.0:
                        self.last_status = f"{provider} 30 RPM guard paused; retry in {wait_s:.0f}s or switch to offline mode."
                return None
            tried.add(slot.key_id)
            self._quota.record_attempt(slot)
            try:
                if provider == "gemini":
                    url = f"{self.GEMINI_BASE}/{self._api.gemini_model}:generateContent"
                    gen_cfg: dict[str, Any] = {"temperature": 0.0}
                    if want_json:
                        gen_cfg["responseMimeType"] = "application/json"
                    payload = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": gen_cfg,
                    }
                    headers = {"Content-Type": "application/json", "x-goog-api-key": slot.key}
                    status, raw = self._post(url, payload, headers, self._api.timeout_s)
                    if status == 200:
                        cands = json.loads(raw).get("candidates") or []
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        text = str(parts[0].get("text", "")).strip() if parts else ""
                        if text:
                            self.last_backend = f"gemini:{slot.masked}"
                            self.last_status = ""
                            return text
                elif provider == "groq":
                    payload = {
                        "model": self._api.groq_chat_model,
                        "messages": [{"role": "system", "content": system_prompt},
                                     {"role": "user", "content": user_prompt}],
                        "temperature": 0.0,
                    }
                    if want_json:
                        payload["response_format"] = {"type": "json_object"}
                    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {slot.key}"}
                    status, raw = self._post(self.GROQ_CHAT_URL, payload, headers, self._api.timeout_s)
                    if status == 200:
                        choices = json.loads(raw).get("choices") or []
                        text = str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""
                        if text:
                            self.last_backend = f"groq:{slot.masked}"
                            self.last_status = ""
                            return text
                if status in (429, 403):
                    self._quota.mark_rate_limited(slot, raw)
                    self._log.info("API rate/quota hit on %s (%s); rotating.", provider, slot.masked)
                    continue
                if status == 401:
                    self._quota.mark_invalid_today(slot)
                    self._log.warning("API key rejected (401) on %s (%s); rotating.", provider, slot.masked)
                    continue
                self._log.warning("%s HTTP %s: %s", provider, status, raw[:140])
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                self._log.debug("%s request failed: %s", provider, exc)
                if isinstance(exc, OSError):  # includes URLError and timeouts
                    self._cloud_down_until = time.monotonic() + 60.0
                return None

    def plan(self, utterance: str, profile: Any, history: Sequence[Any],
             snapshot: Optional[dict[str, Any]] = None,
             snapshot_fn: Optional[Callable[[], Optional[dict[str, Any]]]] = None) -> Optional[ExecutionPlan]:
        """Resolve command via PlanCache first, then quota-rotated Gemini/Groq/Ollama."""
        snap_domain = "*"
        cached = self._cache.get(utterance, snap_domain)
        if cached is not None:
            self.last_backend = "cache"
            self.last_status = ""
            return cached

        local_ready = self.detect_any_local() is not None
        if not self._has_remote_quota() and not local_ready:
            if self._offline:
                self.last_status = "Offline mode active (no running Ollama/llama-server at 127.0.0.1:11434 or :8080)."
            elif self._keys.has_any():
                self.last_status = "API rate/daily quota reached and no local offline LLM server is running."
            else:
                self.last_status = ""
            return None

        if snapshot is None and snapshot_fn is not None:
            snapshot = snapshot_fn()
        if isinstance(snapshot, dict) and snapshot.get("url"):
            parsed = urlparse(str(snapshot["url"]))
            snap_domain = parsed.netloc or "*"
            cached_dom = self._cache.get(utterance, snap_domain)
            if cached_dom is not None:
                self.last_backend = "cache"
                return cached_dom

        sys_prompt = (
            "You convert English/Hindi/Hinglish voice/text commands into safe browser/PC plans.\n"
            f"Reply STRICT JSON ONLY: {{\"steps\":[{{\"tool\":...,\"args\":{{...}}}}],\"say\":\"short Hinglish/English reply\"}}\n"
            f"Max {self._llm.max_steps} steps. NEVER invent unknown tools. Available tools:\n{self._tool_guide()}"
        )
        safe_prof = {
            "user_name": getattr(profile, "user_name", ""),
            "preferred_language": getattr(profile, "preferred_language", "auto"),
            "favorite_sites": dict(getattr(profile, "favorite_sites", {})),
        }
        recent = [{"user": getattr(h, "user_text", str(h)), "did": getattr(h, "reply_text", "")}
                  for h in list(history)[-self._llm.history_turns:]]
        user_prompt = json.dumps({
            "utterance": utterance,
            "profile": safe_prof,
            "history": recent,
            "page": snapshot or {},
        }, ensure_ascii=False)

        for prov in self._active_providers():
            raw_text = self._call_provider_json(prov, sys_prompt, user_prompt, want_json=True)
            if not raw_text:
                continue
            try:
                m = re.search(r"\{.*\}", raw_text, re.DOTALL)
                obj = json.loads(m.group(0) if m else raw_text)
                validated = validate_plan(obj, max_steps=self._llm.max_steps)
                plan = ExecutionPlan(validated.steps, validated.say_text, source=prov)
                self._cache.put(utterance, plan, snap_domain)
                return plan
            except (json.JSONDecodeError, VoiceAgentError) as exc:
                self._log.debug("Invalid Tier-2 plan from %s: %s", prov, exc)

        if not self._offline and self._keys.has_any() and not self._has_remote_quota() and not local_ready:
            self.last_status = "API quota reached; check `quota` or add another key."
        return None

    def summarize(self, page_text: str) -> Optional[str]:
        sys_p = "Summarize the webpage concisely in 3 bullet points (match user's English/Hinglish clarity)."
        for prov in self._active_providers():
            ans = self._call_provider_json(prov, sys_p, page_text[:4500], want_json=False)
            if ans:
                return ans
        return None

    def answer(self, question: str) -> Optional[str]:
        sys_p = "Answer concisely in 1-3 clear sentences."
        for prov in self._active_providers():
            ans = self._call_provider_json(prov, sys_p, question, want_json=False)
            if ans:
                return ans
        return None


OllamaPlanner = HybridPlanner


def _split_merged_sites(parts: list[str], resolver: Any, profile: Any) -> list[str]:
    """Split space-separated site names (e.g. after comma stripping) while keeping multi-word sites like 'stack overflow'."""
    out: list[str] = []
    for chunk in parts:
        tokens = chunk.split()
        if len(tokens) <= 1 or "." in chunk:
            out.append(chunk)
            continue
        tgt = resolver.resolve(chunk, profile)
        if tgt.kind == "url":
            out.append(chunk)
            continue
        i = 0
        sub: list[str] = []
        while i < len(tokens):
            if i + 1 < len(tokens):
                pair = f"{tokens[i]} {tokens[i + 1]}"
                if resolver.resolve(pair, profile).kind == "url":
                    sub.append(pair)
                    i += 2
                    continue
            if resolver.resolve(tokens[i], profile).kind == "url":
                sub.append(tokens[i])
                i += 1
                continue
            sub.append(tokens[i])
            i += 1
        out.extend(sub if len(sub) > 1 and all(resolver.resolve(x, profile).kind == "url" for x in sub) else [chunk])
    return out


def _with_outcome(proto: Any, *, kind: str, plan: Optional[ExecutionPlan], message: str) -> Any:
    """Create updated router outcome safely whether proto is NamedTuple, dataclass, or custom class."""
    if hasattr(proto, "_replace"):
        return proto._replace(kind=kind, plan=plan, message=message)
    try:
        return replace(proto, kind=kind, plan=plan, message=message)
    except TypeError:
        return type("_Outcome", (), {"kind": kind, "plan": plan, "message": message})()


class SmartCommandRouter(CommandRouter):
    """Extends CommandRouter with case-safe API key saving and batch multi-tab routing."""

    _SET_KEY_RE = re.compile(
        r"^(?:set|add)\s+(?P<provider>gemini|groq)\s+(?:api\s+)?key\s+(?P<key>\S+)\s*$",
        re.IGNORECASE,
    )
    _BATCH_TABS_RE = re.compile(
        r"^(?:open|launch|visit)\s+(?P<sites>.+?)\s+in\s+(?:new\s+|separate\s+)?tabs$|"
        r"^naya\s+tabs\s+me(?:in)?\s+(?P<sites2>.+?)\s+kholo$",
        re.IGNORECASE,
    )

    _OFFLINE_RE = re.compile(
        r"^(?:offline\s+mode\s+(?P<state>on|off)|(?P<go>go\s+offline|go\s+online|offline\s+chalu\s+karo|online\s+chalu\s+karo))$",
        re.IGNORECASE,
    )

    def __init__(self, parser: IntentParser, profiles: ProfileStore, llm: Optional[Any],
                 logger: logging.Logger, keys: Optional[APIKeyStore] = None,
                 quota: Optional[QuotaRotator] = None) -> None:
        super().__init__(parser, profiles, llm, logger)
        self._keys = keys
        self._quota = quota

    def route(self, text: str, snapshot_fn: Optional[Callable[[], Optional[dict[str, Any]]]] = None) -> Any:
        m_off = self._OFFLINE_RE.match(text.strip())
        if m_off:
            base = super().route("help")
            st = (m_off.group("state") or m_off.group("go") or "").lower()
            enable = ("on" in st and "online" not in st) or "offline" in st
            if self._llm is not None and hasattr(self._llm, "set_offline"):
                self._llm.set_offline(enable)
                local = self._llm.detect_any_local() if hasattr(self._llm, "detect_any_local") else None
                detail = f" (local LLM: {local})" if (enable and local) else (" (Tier-1 + PlanCache + Macros active)" if enable else "")
                return _with_outcome(base, kind="reply", plan=None,
                                     message=f"Offline mode {'ON' if enable else 'OFF'}{detail}.")
            return _with_outcome(base, kind="reply", plan=None, message=f"Offline mode {'ON' if enable else 'OFF'}.")

        m_key = self._SET_KEY_RE.match(text.strip())
        if m_key:
            base = super().route("help")
            if self._keys is None:
                return _with_outcome(base, kind="reply", plan=None, message="API key store not active.")
            prov = m_key.group("provider").lower()
            raw_key = m_key.group("key").strip()
            total = self._keys.add_key(prov, raw_key)
            if self._quota is not None:
                self._quota.clear_key_cooldown(prov, raw_key)
                rem = self._quota.remaining_for(prov)
                msg = f"Saved {prov} API key ({mask_secret(raw_key)}). Keys: {total} | Remaining today: {rem}."
            else:
                msg = f"Saved {prov} API key ({mask_secret(raw_key)}). Total keys: {total}."
            return _with_outcome(base, kind="reply", plan=None, message=msg)

        norm = normalize_hinglish(text, self._profiles.get().aliases)
        m_tabs = self._BATCH_TABS_RE.match(norm)
        if m_tabs:
            sites = (m_tabs.group("sites") or m_tabs.group("sites2") or "").strip()
            base = super().route("help")
            plan = ExecutionPlan((PlanStep("open_tabs", {"sites": sites}),), source="tier1")
            return _with_outcome(base, kind="plan", plan=plan, message="")

        out = super().route(text, snapshot_fn=snapshot_fn)
        if (out.kind != "plan" and self._llm is not None
                and getattr(self._llm, "last_status", "")
                and isinstance(out.message, str)
                and out.message.startswith("Not understood")):
            return _with_outcome(out, kind=out.kind, plan=out.plan,
                                 message=f"{out.message}\n[Info] {self._llm.last_status}")
        return out


class LocalAgentServer:
    """Zero-dependency offline localhost HTTP UI & JSON control server (--server, 127.0.0.1 only)."""

    _HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Batu Offline Server</title>
<style>body{font-family:system-ui,sans-serif;background:#11161d;color:#e7edf5;max-width:760px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.3rem}form{display:flex;gap:.5rem;margin:1rem 0}input{flex:1;padding:.7rem;border-radius:8px;border:1px solid #2b3544;background:#19212c;color:#fff;font-size:1rem}
button{padding:.7rem 1rem;border-radius:8px;border:0;background:#3a7bfd;color:#fff;font-weight:600;cursor:pointer}
button.sec{background:#283241}pre{background:#0b0f14;border:1px solid #26303d;padding:1rem;border-radius:8px;white-space:pre-wrap;min-height:140px}
.row{display:flex;flex-wrap:wrap;gap:.5rem;margin-bottom:.75rem}</style></head><body>
<h1>Batu Local Control Server (127.0.0.1)</h1>
<div class="row">
  <button class="sec" onclick="send('quota')">Quota</button>
  <button class="sec" onclick="send('list browsers')">Browsers</button>
  <button class="sec" onclick="send('list tabs')">Tabs</button>
  <button class="sec" onclick="send('offline mode on')">Offline ON</button>
  <button class="sec" onclick="send('offline mode off')">Offline OFF</button>
  <button class="sec" onclick="send('open brave tor')">New Brave Tor</button>
</div>
<form onsubmit="event.preventDefault();send(document.getElementById('cmd').value);document.getElementById('cmd').value=''">
  <input id="cmd" placeholder="Type command (e.g. open youtube, list tabs, new brave work)" autofocus>
  <button type="submit">Run</button>
</form><pre id="out">Ready.</pre>
<script>async function send(txt){if(!txt)return;const r=await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:txt})});
const j=await r.json();document.getElementById('out').textContent=(j.lines||[]).join('\\n')||j.error||'Done.';}</script></body></html>"""

    def __init__(self, agent: VoiceAgent, pool: BrowserPoolService, quota: QuotaRotator,
                 cache: PlanCache, llm: HybridPlanner, stop_event: threading.Event,
                 logger: logging.Logger, port: int = 8765) -> None:
        self._agent = agent
        self._pool = pool
        self._quota = quota
        self._cache = cache
        self._llm = llm
        self._stop = stop_event
        self._log = logger
        self.port = int(port)
        self._httpd: Any = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> int:
        """Bind strictly to 127.0.0.1 and start daemon HTTP thread cleanly."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        srv_ref = self

        class _Req(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _json(self, code: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _trusted(self) -> bool:
                allowed = {f"127.0.0.1:{srv_ref.port}", f"localhost:{srv_ref.port}"}
                origin = self.headers.get("Origin")
                return (self.headers.get("Host") in allowed
                        and (not origin or origin in {f"http://{h}" for h in allowed}))

            def do_GET(self) -> None:
                if not self._trusted():
                    self._json(403, {"ok": False, "error": "Forbidden"})
                    return
                if self.path == "/" or self.path.startswith("/?"):
                    body = srv_ref._HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/api/status":
                    self._json(200, {
                        "offline_mode": srv_ref._llm.offline_mode,
                        "local_llm": srv_ref._llm.detect_any_local(),
                        "browsers": srv_ref._pool.list_sessions(),
                        "quota": srv_ref._quota.summary_lines(),
                        "cache_entries": srv_ref._cache.size(),
                    })
                    return
                self._json(404, {"error": "Not found"})

            def do_POST(self) -> None:
                ctype = self.headers.get("Content-Type", "")
                n = min(16384, max(0, int(self.headers.get("Content-Length", "0") or 0)))
                if not self._trusted() or not ctype.startswith("application/json"):
                    if n > 0:
                        self.rfile.read(n)
                    self._json(403, {"ok": False, "error": "Forbidden"})
                    return
                if self.path != "/api/command":
                    if n > 0:
                        self.rfile.read(n)
                    self._json(404, {"error": "Not found"})
                    return
                try:
                    raw = self.rfile.read(n)
                    payload = json.loads(raw.decode("utf-8"))
                    cmd = str(payload.get("text", "")).strip()
                    if not cmd:
                        self._json(400, {"ok": False, "error": "Empty command"})
                        return
                    lines = srv_ref._agent.execute_and_capture(cmd)
                    self._json(200, {"ok": True, "lines": lines})
                except Exception as exc:
                    self._json(400, {"ok": False, "error": str(exc)})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), _Req)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="local-agent-server", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


# =============================================================================
# 12. DIAGNOSTICS (--doctor, --calibrate, --selftest) & MAIN
# =============================================================================
def run_doctor(cfg: AgentConfig) -> int:
    """Inspect Python, packages, VAD, models, mics, Brave/Chromium, API keys, Ollama, and TTS."""
    say(f"Batu Doctor Report (Python {sys.version.split()[0]}, {platform.system()})")
    failures = 0

    def _row(status: str, label: str, detail: str) -> None:
        say(f"  [{status:<4}] {label:<18} {detail}")

    for mod, pkg, req in (
        ("sounddevice", "sounddevice", False), ("numpy", "numpy", False),
        ("rapidfuzz", "rapidfuzz", True), ("playwright.sync_api", "playwright", True),
        ("faster_whisper", "faster-whisper", False), ("onnxruntime", "onnxruntime", False),
        ("webrtcvad", "webrtcvad-wheels", False), ("vosk", "vosk", False),
        ("pyttsx3", "pyttsx3", False),
    ):
        ok = importlib.util.find_spec(mod.split(".")[0]) is not None
        if ok:
            _row("OK", pkg, "installed")
        elif req:
            failures += 1
            _row("MISS", pkg, f"run: pip install {pkg}")
        else:
            _row("WARN", pkg, f"optional -> pip install {pkg}")

    silero = _find_silero_onnx()
    _row("OK" if silero else "WARN", "Silero VAD", str(silero or "not found (adaptive fallback)"))

    keys = APIKeyStore(cfg.api.keys_path)
    quota = QuotaRotator(keys, cfg.api.quota_path, cfg.api.daily_limit_per_key,
                         cfg.api.cooldown_s, rpm_limit=cfg.api.rpm_limit_per_key)
    cache = PlanCache(cfg.api.plan_cache_path, cfg.api.plan_cache_max_entries)

    env_map = load_env_map(ENV_PATH)
    _row("OK" if ENV_PATH.is_file() else "WARN", ".env file",
         f"{ENV_PATH.name} ({len(env_map)} key/setting(s))" if ENV_PATH.is_file() else f"not created ({ENV_PATH})")

    w_dirs = [d.name for d in cfg.stt.whisper_model_dirs if (d / "model.bin").is_file()]
    v_dirs = [d.name for d in cfg.stt.vosk_model_dirs if (d / "am").is_dir()]
    if w_dirs:
        _row("OK", "Whisper model", ", ".join(w_dirs))
    elif v_dirs:
        _row("WARN", "Whisper model", "none (English-only Vosk present; download faster-whisper-small for Hindi)")
    elif not cfg.api.offline_mode and keys.has_any("groq"):
        _row("OK", "Speech STT", f"Groq cloud Whisper ({quota.remaining_for('groq')} req left today)")
    else:
        _row("WARN", "Speech model", f"none (Text mode works; add Whisper in {MODELS_DIR} or set GROQ_API_KEY in .env)")

    if v_dirs:
        _row("OK", "Vosk fallback", ", ".join(v_dirs))

    if importlib.util.find_spec("sounddevice") is not None:
        try:
            import sounddevice as sd
            dev = sd.query_devices(None, "input")
            _row("OK", "Microphone", f"{dev.get('name')} ({int(dev.get('default_samplerate', 0))} Hz)")
        except Exception as exc:
            _row("WARN", "Microphone", f"unavailable: {exc}")

    brave_exe = find_brave_executable()
    _row("OK" if brave_exe else "WARN", "Brave browser", str(brave_exe) if brave_exe else "not found (will use Chromium)")

    chrom_ok = False
    if importlib.util.find_spec("playwright") is not None:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                exe = Path(p.chromium.executable_path)
            chrom_ok = exe.exists()
            _row("OK" if chrom_ok else "WARN", "Chromium",
                 str(exe) if chrom_ok else "optional -> python -m playwright install chromium")
        except Exception as exc:
            _row("WARN", "Chromium", str(exc))
    if not brave_exe and not chrom_ok:
        failures += 1
        _row("MISS", "Browser", "install Brave or run: python -m playwright install chromium")

    for line in quota.summary_lines()[1:]:
        _row("OK" if "ready" in line else "WARN", "Cloud API", line.strip("- "))
    _row("OK", "Plan cache", f"{cache.size()} cached plan(s) ({cfg.api.plan_cache_path.name})")

    log = logging.getLogger("voice_agent.doctor")
    ollama = HybridPlanner(cfg.llm, cfg.api, keys, quota, cache, log)
    local_llm = ollama.detect_any_local()
    _row("OK" if local_llm else "WARN", "Offline LLM",
         f"{local_llm} (keep_alive={cfg.llm.keep_alive})"
         if local_llm else "none running -> optional: ollama pull qwen2.5:3b (or llama-server on :8080)")

    _row("OK" if cfg.profile_path.exists() else "WARN", "Profile", str(cfg.profile_path))
    return EXIT_RUNTIME if failures else EXIT_OK


def run_selftest(cfg: AgentConfig) -> int:
    """Comprehensive non-interactive self-test (195+ English/Hindi/Hinglish + pool/quota checks)."""
    specs = _extra_intent_specs() + build_intent_specs(INTENTS)
    parser = IntentParser(cfg.nlu, specs)
    resolver = SiteResolver(cfg.browser, cfg.nlu)
    log = logging.getLogger("voice_agent.selftest")
    profiles = ProfileStore(None, log)
    keys_st = APIKeyStore(None, env={})
    quota_st = QuotaRotator(keys_st, None, daily_limit=28, cooldown_s=60.0)
    cache_st = PlanCache(None, max_entries=50)
    router = SmartCommandRouter(parser, profiles, None, log, keys=keys_st, quota=quota_st)

    passed = 0
    failed = 0

    def check(ok: bool, tag: str, msg: str) -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
        else:
            failed += 1
        say(f"{'PASS' if ok else 'FAIL'}  {tag:<10} {msg}")

    # 1. Identical Hinglish / Devanagari / Phonetic normalization
    equiv = ("यूट्यूब खोलो", "youtube kholo", "you tube open karo")
    norms = [normalize_hinglish(p) for p in equiv]
    check(len(set(norms)) == 1 and norms[0] == "youtube kholo", "hinglish",
          f"{equiv!r} -> {norms}")

    # 2. Tier-1 single & Hindi/Hinglish/English intents (100+ phrases)
    tier1_cases: list[tuple[str, str, dict[str, Any]]] = [
        ("open youtube", "open_site", {"site": "youtube"}),
        ("please open youtube", "open_site", {"site": "youtube"}),
        ("youtube kholo", "open_site", {"site": "youtube"}),
        ("youtube chalao", "open_site", {"site": "youtube"}),
        ("youtube follow", "open_site", {"site": "youtube"}),
        ("often you do", "open_site", {"site": "youtube"}),
        ("play arijit singh songs", "play_media", {"query": "arijit singh songs"}),
        ("open mrbeast channel", "open_channel", {"name": "mrbeast"}),
        ("open that channel", "open_channel", {"name": "__CONTEXT__"}),
        ("what is machine learning", "answer_question", {"query": "machine learning"}),
        ("python kya hai", "answer_question", {"query": "python"}),
        ("search docker here", "search_in_page", {"query": "docker"}),
        ("यूट्यूब खोलो", "open_site", {"site": "youtube"}),
        ("you tube open karo", "open_site", {"site": "youtube"}),
        ("open you do", "open_site", {"site": "youtube"}),
        ("go to github dot com", "open_site", {"site": "github dot com"}),
        ("github kholo", "open_site", {"site": "github"}),
        ("गिटहब खोलो", "open_site", {"site": "github"}),
        ("visit wikipedia", "open_site", {"site": "wikipedia"}),
        ("wikipedia kholo", "open_site", {"site": "wikipedia"}),
        ("launch google", "open_site", {"site": "google"}),
        ("navigate to reddit", "open_site", {"site": "reddit"}),
        ("open stack overflow", "open_site", {"site": "stack overflow"}),
        ("open gmail", "open_site", {"site": "gmail"}),
        ("open linkedin", "open_site", {"site": "linkedin"}),
        ("search for python tutorials", "search", {"query": "python tutorials"}),
        ("google cats", "search", {"query": "cats"}),
        ("look up rust lifetimes", "search", {"query": "rust lifetimes"}),
        ("find best pizza", "search", {"query": "best pizza"}),
        ("python search karo", "search", {"query": "python"}),
        ("python khojo", "search", {"query": "python"}),
        ("python खोजो", "search", {"query": "python"}),
        ("python ढूंढो", "search", {"query": "python"}),
        ("google pe weather batao", "search", {"engine": "google", "query": "weather"}),
        ("google pe weather dikhao", "search", {"engine": "google", "query": "weather"}),
        ("youtube pe lofi music chalao", "search", {"engine": "youtube", "query": "lofi music"}),
        ("scroll down", "scroll", {"direction": "down"}),
        ("scroll down a bit", "scroll", {"direction": "down", "amount": "a bit"}),
        ("scroll down a little", "scroll", {"direction": "down", "amount": "a little"}),
        ("page down", "scroll", {"direction": "down"}),
        ("neeche scroll karo", "scroll", {"direction": "down"}),
        ("नीचे स्क्रॉल करो", "scroll", {"direction": "down"}),
        ("thoda neeche jao", "scroll", {"direction": "down", "amount": "thoda"}),
        ("scroll up", "scroll", {"direction": "up"}),
        ("page up", "scroll", {"direction": "up"}),
        ("upar scroll karo", "scroll", {"direction": "up"}),
        ("ऊपर scroll karo", "scroll", {"direction": "up"}),
        ("ऊपर स्क्रॉल करो", "scroll", {"direction": "up"}),
        ("thoda upar scroll karo", "scroll", {"direction": "up", "amount": "thoda"}),
        ("scroll to top", "scroll", {"direction": "top"}),
        ("sabse upar", "scroll", {"direction": "top"}),
        ("सबसे ऊपर", "scroll", {"direction": "top"}),
        ("scroll to bottom", "scroll", {"direction": "bottom"}),
        ("sabse neeche", "scroll", {"direction": "bottom"}),
        ("सबसे नीचे", "scroll", {"direction": "bottom"}),
        ("go back", "back", {}),
        ("back", "back", {}),
        ("previous page", "back", {}),
        ("wapas jao", "back", {}),
        ("peeche jao", "back", {}),
        ("वापस जाओ", "back", {}),
        ("पीछे जाओ", "back", {}),
        ("go forward", "forward", {}),
        ("next page", "forward", {}),
        ("aage jao", "forward", {}),
        ("आगे जाओ", "forward", {}),
        ("refresh", "reload", {}),
        ("reload the page", "reload", {}),
        ("refresh karo", "reload", {}),
        ("रीलोड करो", "reload", {}),
        ("new tab", "tabs", {"action": "new"}),
        ("open a new tab", "tabs", {"action": "new"}),
        ("naya tab kholo", "tabs", {"action": "new"}),
        ("नया टैब खोलो", "tabs", {"action": "new"}),
        ("new tab with youtube", "tabs", {"action": "new", "site": "youtube"}),
        ("new tab me github kholo", "tabs", {"action": "new", "site": "github"}),
        ("naya tab me google kholo", "tabs", {"action": "new", "site": "google"}),
        ("close tab", "tabs", {"action": "close"}),
        ("tab band karo", "tabs", {"action": "close"}),
        ("टैब बंद करो", "tabs", {"action": "close"}),
        ("close all tabs", "tabs", {"action": "close_all"}),
        ("saare tab band karo", "tabs", {"action": "close_all"}),
        ("next tab", "tabs", {"action": "next"}),
        ("switch tab", "tabs", {"action": "next"}),
        ("agla tab", "tabs", {"action": "next"}),
        ("previous tab", "tabs", {"action": "prev"}),
        ("pichla tab", "tabs", {"action": "prev"}),
        ("switch to tab 2", "tabs", {"action": "switch", "index": "2"}),
        ("click login", "click_text", {"text": "login"}),
        ("click on the sign in", "click_text", {"text": "sign in"}),
        ("login par click karo", "click_text", {"text": "login"}),
        ("login dabao", "click_text", {"text": "login"}),
        ("click first result", "click_nth", {"ordinal": "first", "role": "result"}),
        ("pehla result", "click_nth", {"ordinal": "pehla", "role": "result"}),
        ("dusra link", "click_nth", {"ordinal": "dusra", "role": "link"}),
        ("teesra result", "click_nth", {"ordinal": "teesra", "role": "result"}),
        ("type hello world", "type_text", {"text": "hello world"}),
        ("likho namaste", "type_text", {"text": "namaste"}),
        ("press enter", "press_key", {"key": "enter"}),
        ("hit escape", "press_key", {"key": "escape"}),
        ("enter dabao", "press_key", {"key": "enter"}),
        ("press page down", "press_key", {"key": "page down"}),
        ("take a screenshot", "screenshot", {}),
        ("screenshot lo", "screenshot", {}),
        ("स्क्रीनशॉट लो", "screenshot", {}),
        ("read page", "read_page", {}),
        ("page padho", "read_page", {}),
        ("summarize page", "summarize_page", {}),
        ("page summarize karo", "summarize_page", {}),
        ("play video", "video_control", {"action": "play"}),
        ("video chalao", "video_control", {"action": "play"}),
        ("pause video", "video_control", {"action": "pause"}),
        ("video roko", "video_control", {"action": "pause"}),
        ("fullscreen", "video_control", {"action": "fullscreen"}),
        ("seek forward 15 seconds", "video_control", {"action": "seek", "direction": "forward", "seconds": "15"}),
        ("mute", "set_volume", {"mode": "mute"}),
        ("volume up", "set_volume", {"mode": "up"}),
        ("awaaz badhao", "set_volume", {"mode": "awaaz badhao"}),
        ("set volume to 40", "set_volume", {"level": "40"}),
        ("open app notepad", "open_app", {"name": "notepad"}),
        ("open folder data", "open_folder", {"name": "data"}),
        ("set timer for 5 minutes", "set_timer", {"amount": "5", "unit": "minutes"}),
        ("take a note buy milk", "take_note", {"text": "buy milk"}),
        ("what is the time", "tell_time", {"kind": "time"}),
        ("आज की तारीख", "tell_time", {"kind": "date"}),
        ("aaj ki tareekh", "tell_time", {"kind": "date"}),
        ("पहला रिजल्ट खोलो", "click_nth", {"ordinal": "pehla", "role": "result"}),
        ("वीडियो रोको", "video_control", {"action": "pause"}),
        ("first result", "click_nth", {"ordinal": "first", "role": "result"}),
        ("thoda neeche", "scroll", {"direction": "down", "amount": "thoda"}),
        ("pause", "pause_agent", {}),
        ("ruko", "pause_agent", {}),
        ("resume", "resume_agent", {}),
        ("chalu karo", "resume_agent", {}),
        ("help", "help", {}),
        ("madad", "help", {}),
        ("stop listening", "exit_agent", {}),
        ("program band karo", "exit_agent", {}),
    ]
    for phrase, tool, exp in tier1_cases:
        intent = parser.parse(phrase)
        ok = intent is not None and intent.tool == tool and all(
            intent.slots.get(k) == v for k, v in exp.items())
        check(ok, "tier1", f"{phrase!r} -> {intent.tool if intent else None} {dict(intent.slots) if intent else {}}")

    # 3. Multi-step compound commands
    r_multi = router.route("open youtube and search for lofi")
    ok_multi = (r_multi.kind == "plan" and r_multi.plan is not None
                and len(r_multi.plan.steps) == 2
                and r_multi.plan.steps[0].tool == "open_site"
                and r_multi.plan.steps[1].tool == "search")
    check(ok_multi, "multi", "open youtube and search for lofi -> 2 steps")
    r_multi2 = router.route("open youtube and gmail")
    check(r_multi2.kind == "plan" and r_multi2.plan is not None and len(r_multi2.plan.steps) == 2,
          "multi", "open youtube and gmail -> 2 steps")
    r_en_corr = router.route("no, I said scroll down")
    check(r_en_corr.kind == "plan" and r_en_corr.plan is not None
          and r_en_corr.plan.steps[0].tool == "scroll", "correct", "English correction runs")

    # 4. Site resolution & safety
    url_cases = [
        ("youtube", "https://www.youtube.com"),
        ("you do", "https://www.youtube.com"),
        ("github dot com", "https://github.com"),
        ("यूट्यूब", "https://www.youtube.com"),
        ("banana", "https://duckduckgo.com/?q=banana"),
    ]
    for s, u in url_cases:
        check(resolver.url_for_site(s, profiles.get()) == u, "url", f"{s!r} -> {u}")
    for bad in ("javascript:alert(1)", "file:///etc/passwd", "ftp://example.com"):
        try:
            resolver.resolve(bad)
            check(False, "url_block", bad)
        except ActionError:
            check(True, "url_block", bad)

    # 5. Macros, corrections & context
    m_out = router.route("jab main 'morning' bolun to youtube aur gmail kholo")
    check(m_out.kind == "reply" and "morning" in profiles.get().macros, "macro", "saved voice macro")
    m_run = router.route("morning")
    check(m_run.kind == "plan" and m_run.plan is not None and len(m_run.plan.steps) == 2,
          "macro", "macro expanded to 2 steps")

    router.route("xyzzy gibberish")
    c_out = router.route("nahi, maine open github bola tha")
    check(c_out.kind == "plan" and "xyzzy gibberish" in profiles.get().corrections,
          "correct", "saved correction and executed intended")
    c_re = router.route("xyzzy gibberish")
    check(c_re.kind == "plan" and c_re.plan is not None and c_re.plan.steps[0].tool == "open_site",
          "correct", "correction auto-applied")

    ctx_out = router.route("dobara")
    check(ctx_out.kind == "plan" and ctx_out.plan is not None and ctx_out.plan.source == "context",
          "context", "dobara replays last plan")

    # 6. Hallucination filter
    class _Seg:
        def __init__(self, cr: float = 1.2, lp: float = -0.3, nsp: float = 0.1) -> None:
            self.compression_ratio, self.avg_logprob, self.no_speech_prob = cr, lp, nsp

    check(bool(is_hallucination("thanks for watching", [_Seg()], cfg.stt)), "halluc", "drops thanks for watching")
    check(bool(is_hallucination("you you you you", [_Seg()], cfg.stt)), "halluc", "drops repeat loop")
    check(bool(is_hallucination("open youtube", [_Seg(cr=3.0)], cfg.stt)), "halluc", "drops high compression")
    check(bool(is_hallucination("open youtube", [_Seg(lp=-1.8)], cfg.stt)), "halluc", "drops low logprob")
    check(not is_hallucination("open youtube", [_Seg()], cfg.stt), "halluc", "keeps valid utterance")

    # 7. Tier-2 schema validator & safety
    p_ok = validate_plan({"steps": [{"tool": "open_site", "args": {"site": "youtube"}}], "say": "ok"})
    check(len(p_ok.steps) == 1, "llm_val", "accepts valid Tier-2 plan")
    for bad_plan in (
        {"steps": [{"tool": "exec_python", "args": {}}]},
        {"steps": [{"tool": "scroll", "args": {"direction": "down"}}] * 7},
        {"steps": [{"tool": "open_site", "args": {"site": "javascript:alert(1)"}}]},
    ):
        try:
            validate_plan(bad_plan, max_steps=6)
            check(False, "llm_val", f"rejected {bad_plan}")
        except (ActionError, BrowserError):
            check(True, "llm_val", "rejected unsafe/invalid Tier-2 plan")

    # 8. Registry coverage & safety allowlist
    reg = ActionRegistry(log)
    tools = AgentTools(None, cfg, profiles, resolver, build_help_text(specs), None, lambda m: None, log,
                       keys=keys_st, quota=quota_st, cache=cache_st)
    tools.register(reg)
    try:
        reg.validate([t.name for t in TOOL_SPECS])
        check(True, "registry", "all TOOL_SPECS registered")
    except ConfigError:
        check(False, "registry", "all TOOL_SPECS registered")
    check(not reg.dispatch(PlanStep("open_app", {"name": "evil_app"})).ok,
          "safety", "blocked un-allowlisted app")
    check(not reg.dispatch(PlanStep("open_folder", {"name": "/etc"})).ok,
          "safety", "blocked un-allowlisted folder")
    confirm_res = reg.dispatch(PlanStep("tabs", {"action": "close_all"}))
    check(bool(confirm_res.needs_confirm), "safety", "close_all requests confirmation")

    # 9. Non-matching gibberish & pause/resume
    for neg in ("", "   ", "asdfghjkl qwerty"):
        check(parser.parse(neg) is None, "neg", f"{neg!r} -> None")

    # 10. Silero VAD ONNX check (if installed)
    silero = _find_silero_onnx()
    if silero and importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("numpy"):
        import numpy as np
        vad = SileroFrameVAD(silero, 0.5, 0.35)
        voiced, prob = vad.is_speech(np.zeros(512, dtype=np.int16).tobytes())
        check(not voiced and 0.0 <= prob <= 1.0, "vad", f"Silero silence prob={prob:.3f}")
    else:
        check(True, "vad", "Silero optional check skipped")

    # 11. Optimization checks: lazy snapshot on Tier-1, N-best rescue, anti-aliased resampler, echo filter
    snap_calls = [0]

    def _count_snap() -> dict[str, Any]:
        snap_calls[0] += 1
        return {"url": "https://example.com"}

    r_fast = router.route("scroll down", snapshot_fn=_count_snap)
    check(r_fast.kind == "plan" and snap_calls[0] == 0, "opt_snap", "Tier-1 skips browser snapshot")
    out_alt, chosen_alt = router.route_alternatives(("gibberishxyz", "open youtube"), snapshot_fn=_count_snap)
    check(out_alt.kind == "plan" and chosen_alt == "open youtube", "opt_nbest", "N-best rescues mishearing")
    if importlib.util.find_spec("numpy"):
        import numpy as np
        resampler = StreamResampler(44100, 16000, np)
        t = np.arange(1411, dtype=np.float32) / 44100.0
        tone = (np.sin(2.0 * np.pi * 500.0 * t) * 4000.0).astype(np.int16)
        out16 = resampler.process(tone)
        norm_pcm, n_rms, n_peak = normalize_utterance_pcm(out16.tobytes(), np)
        check(abs(len(out16) - 512) <= 2 and n_peak <= 32767 and len(norm_pcm) == len(out16.tobytes()),
              "opt_audio", f"44.1k->16k {len(out16)} samples, rms={n_rms:.1f}")
    fake_bus = EventBus(None, log)
    fake_tts = TTSFeedback(replace(cfg.tts, enabled=True), profiles, fake_bus, log)
    fake_agent = VoiceAgent(cfg, profiles, fake_bus, router, reg, None, fake_tts,
                            threading.Event(), log, notify=lambda m: None)
    fake_agent.note_tts_activity("Theek hai youtube khol raha hoon", True)
    check(fake_agent._is_tts_echo("theek hai youtube khol raha hoon"), "opt_echo", "suppresses own TTS echo")
    check(not fake_agent._is_tts_echo("ruko"), "opt_echo", "allows barge-in stop word")

    # 12. Natural-language / non-keyword / channel-chain / voice training checks
    r_chain = router.route("open youtube and open that channel")
    check(r_chain.kind == "plan" and r_chain.plan is not None
          and len(r_chain.plan.steps) == 2
          and r_chain.plan.steps[0].tool == "open_site"
          and r_chain.plan.steps[1].tool == "open_channel",
          "nl_chain", "open youtube and open that channel -> 2-step chain")
    r_conv = router.route("can you please scroll down the page right now")
    check(r_conv.kind == "plan" and r_conv.plan is not None and r_conv.plan.steps[0].tool == "scroll",
          "nl_tier15", "conversational wrapper + prototype match")
    r_vol = router.route("make the sound louder please")
    check(r_vol.kind == "plan" and r_vol.plan is not None and r_vol.plan.steps[0].tool == "set_volume",
          "nl_tier15", "natural volume increase")
    r_train = router.route("learn that chill time means play lofi music")
    check(r_train.kind == "reply" and "chill time" in profiles.get().macros,
          "nl_train", "learn that ... means ... trains macro")

    # 13. Multi-tab, multi-Brave, QuotaRotator, PlanCache, GroqSTT rotation & LazyUnload checks
    ext_cases: list[tuple[str, str, dict[str, Any]]] = [
        ("quota", "api_quota", {"action": "status"}),
        ("api status", "api_quota", {"action": "status"}),
        ("list tabs", "tabs", {"action": "list"}),
        ("switch to youtube tab", "tabs", {"action": "switch", "target": "youtube"}),
        ("github tab pe jao", "tabs", {"action": "switch", "target": "github"}),
        ("close reddit tab", "tabs", {"action": "close", "target": "reddit"}),
        ("open youtube, github and gmail in new tabs", "open_tabs", {"sites": "youtube github and gmail"}),
        ("open brave tor", "browser_session", {"action": "new"}),
        ("new brave work", "browser_session", {"action": "new", "target": "work"}),
        ("list browsers", "browser_session", {"action": "list"}),
        ("switch browser work", "browser_session", {"action": "switch", "target": "work"}),
        ("close browser work", "browser_session", {"action": "close", "target": "work"}),
    ]
    for phrase, tool, exp in ext_cases:
        intent = parser.parse(phrase)
        ok = intent is not None and intent.tool == tool and all(
            intent.slots.get(k) == v for k, v in exp.items())
        check(ok, "ext_t1", f"{phrase!r} -> {intent.tool if intent else None} {dict(intent.slots) if intent else {}}")

    r_batch = router.route("open youtube, github and gmail in new tabs")
    check(r_batch.kind == "plan" and r_batch.plan is not None and len(r_batch.plan.steps) == 1
          and r_batch.plan.steps[0].tool == "open_tabs",
          "batch_tab", "comma+and batch stays single open_tabs step")

    r_key = router.route("set gemini key AIzaSyMixedCaseTest9876")
    check(r_key.kind == "reply" and "AIza...9876" in r_key.message
          and "AIzaSyMixedCaseTest9876" not in r_key.message
          and keys_st.get_keys("gemini") == ("AIzaSyMixedCaseTest9876",),
          "key_mask", "case preserved on save & masked in reply")

    sim_date = ["2026-12-11"]
    sim_now = [1000.0]
    rot_keys = APIKeyStore(None, env={
        "GEMINI_API_KEYS": "AIzaKeyOne1111,AIzaKeyTwo2222",
        "GROQ_API_KEYS": "gsk_KeyThree3333",
    })
    rot = QuotaRotator(rot_keys, None, daily_limit=2, cooldown_s=120.0,
                       date_fn=lambda: sim_date[0], time_fn=lambda: sim_now[0])
    calls: list[str] = []

    def _mock_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> tuple[int, str]:
        if "generativelanguage.googleapis.com" in url:
            key = headers.get("x-goog-api-key", "")
            calls.append(f"gemini:{mask_secret(key)}")
            if key == "AIzaKeyOne1111":
                return 429, '{"error":{"message":"rate limit"}}'
            plan_txt = json.dumps({"steps": [{"tool": "open_site", "args": {"site": "github"}}], "say": "ok"})
            return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": plan_txt}]}}]})
        if "api.groq.com" in url:
            calls.append("groq")
            plan_txt = json.dumps({"steps": [{"tool": "scroll", "args": {"direction": "down"}}], "say": "scrolling"})
            return 200, json.dumps({"choices": [{"message": {"content": plan_txt}}]})
        return 503, ""

    cache_mock = PlanCache(None, max_entries=20)
    planner_mock = HybridPlanner(replace(cfg.llm, enabled=False), cfg.api, rot_keys, rot, cache_mock, log,
                                 transport=_mock_post)
    p1 = planner_mock.plan("please take me to git hub", profiles.get(), [])
    check(p1 is not None and p1.source == "gemini" and calls == ["gemini:AIza...1111", "gemini:AIza...2222"],
          "api_rot", f"429 rotates key1->key2 cleanly: {calls}")
    before_cache = len(calls)
    p1_cached = planner_mock.plan("please take me to git hub", profiles.get(), [])
    check(p1_cached is not None and p1_cached.source == "cache" and len(calls) == before_cache,
          "plan_cache", "repeated phrase uses cache with 0 API calls")

    p2 = planner_mock.plan("move the page downwards", profiles.get(), [])
    check(p2 is not None and p2.source == "gemini", "api_cap", "gemini key2 serves 2nd daily call")
    p3 = planner_mock.plan("slide down slightly", profiles.get(), [])
    check(p3 is not None and p3.source == "groq" and calls[-1] == "groq",
          "api_failover", "daily-capped gemini fails over to groq cleanly")
    sim_now[0] += 130.0
    check(rot.remaining_for("gemini") == 1, "api_cd", "cooled-down key1 recovers 1 remaining slot after cooldown")
    sim_date[0] = "2026-12-12"
    check(rot.remaining_for("gemini") == 4 and rot.remaining_for("groq") == 2,
          "api_roll", "daily quota resets automatically at midnight date change")

    stt_calls: list[str] = []

    def _mock_groq_stt(url: str, data: bytes, headers: dict[str, str], timeout_s: float) -> tuple[int, str]:
        auth = headers.get("Authorization", "")
        stt_calls.append(mask_secret(auth.replace("Bearer ", "")))
        if "gsk_SttOne1111" in auth:
            return 429, "rate limit per day exceeded"
        return 200, json.dumps({"text": "youtube kholo", "language": "hi", "segments": []})

    stt_keys = APIKeyStore(None, env={"GROQ_API_KEYS": "gsk_SttOne1111,gsk_SttTwo2222"})
    stt_rot = QuotaRotator(stt_keys, None, daily_limit=5, cooldown_s=60.0)
    groq_stt = GroqWhisperSTT(cfg.api, cfg.stt, stt_rot, log, post_raw=_mock_groq_stt)
    tr_stt = groq_stt.transcribe(b"\x00\x00" * 1600, "auto")
    check(tr_stt.text == "youtube kholo" and len(stt_calls) == 2 and tr_stt.language == "hi",
          "groq_stt", f"GroqWhisperSTT rotated keys cleanly: {stt_calls}")

    pool = BrowserPoolService(cfg.browser, cfg.browser_pool, log)
    check(not pool.is_running(), "lazy_pool", "BrowserPoolService stays idle (0 browsers) until first command")

    split_sites = _split_merged_sites(["youtube stack overflow", "gmail"], resolver, profiles.get())
    check(split_sites == ["youtube", "stack overflow", "gmail"], "split_site",
          f"keeps multi-word site while splitting merged sites: {split_sites}")

    lazy_loads = [0]

    class _FakeInnerSTT(SpeechRecognizer):
        def transcribe(self, pcm_16k: bytes, language_pref: str, prompt: str = "", hotwords: str = "") -> TranscriptResult:
            return TranscriptResult("open youtube", "en", 0.9)

        def reset(self) -> None:
            pass

    def _mk_stt() -> SpeechRecognizer:
        lazy_loads[0] += 1
        return _FakeInnerSTT()

    lazy_stt = LazyUnloadSTT(_mk_stt, idle_unload_s=15.0, logger=log)
    check(lazy_loads[0] == 0, "lazy_stt", "STT stays unloaded (0 MB) before first speech")
    tr_lazy = lazy_stt.transcribe(b"\x00\x00", "en")
    check(lazy_loads[0] == 1 and tr_lazy.text == "open youtube", "lazy_stt", "loads on first speech")
    lazy_stt._last_used = time.monotonic() - 30.0
    check(lazy_stt.maybe_unload() is True and lazy_stt._inner is None, "lazy_stt", "unloads idle STT to free RAM")

    # 14. .env parsing, 30 RPM window, strict offline mode & LocalAgentServer checks
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        env_p = Path(td) / ".env"
        env_p.write_text('# comment\nGEMINI_API_KEY="AIzaDotEnvOne1234"\nGROQ_API_KEY=your_key_here\nAPI_RPM_LIMIT=28\n', encoding="utf-8")
        env_keys = APIKeyStore(None, env={}, dotenv_path=None)
        parsed_env = load_env_map(env_p)
        check(parsed_env.get("GEMINI_API_KEY") == "AIzaDotEnvOne1234" and "GROQ_API_KEY" not in parsed_env,
              "dotenv", f"parses .env keys cleanly & skips placeholders: {list(parsed_env)}")
        live_keys = APIKeyStore(None, env=parsed_env, dotenv_path=None)
        rpm_now = [2000.0]
        rpm_rot = QuotaRotator(live_keys, None, daily_limit=1500, rpm_limit=2, cooldown_s=65.0, time_fn=lambda: rpm_now[0])
        s1 = rpm_rot.acquire_key("gemini"); assert s1 is not None; rpm_rot.record_attempt(s1)
        s2 = rpm_rot.acquire_key("gemini"); assert s2 is not None; rpm_rot.record_attempt(s2)
        s3 = rpm_rot.acquire_key("gemini")
        wait_s = rpm_rot.rpm_wait_seconds("gemini")
        rpm_now[0] += 61.0
        s4 = rpm_rot.acquire_key("gemini")
        check(s3 is None and wait_s > 0.0 and s4 is not None, "rpm_limit",
              f"28/30 RPM window caps burst cleanly & unlocks after 60s (wait={wait_s:.1f}s)")

    off_router = SmartCommandRouter(parser, profiles, planner_mock, log, keys=keys_st, quota=quota_st)
    r_off = off_router.route("offline mode on")
    check(r_off.kind == "reply" and planner_mock.offline_mode is True, "offline", "offline mode toggles ON cleanly")
    calls_before_off = len(calls)
    check(planner_mock.plan("unique offline uncached phrase xyz", profiles.get(), []) is None
          and len(calls) == calls_before_off,
          "offline", "offline mode makes 0 Gemini/Groq API calls")
    off_router.route("offline mode off")

    srv_bus = EventBus(None, log)
    srv_tts = TTSFeedback(replace(cfg.tts, enabled=False), profiles, srv_bus, log)
    srv_stop = threading.Event()
    srv_agent = VoiceAgent(cfg, profiles, srv_bus, off_router, reg, None, srv_tts, srv_stop, log, notify=lambda m: None)
    srv_pool = BrowserPoolService(cfg.browser, cfg.browser_pool, log)
    httpd_agent = LocalAgentServer(srv_agent, srv_pool, quota_st, cache_st, planner_mock, srv_stop, log, port=0)
    bport = httpd_agent.start()
    try:
        with _urlopen_smart(f"http://127.0.0.1:{bport}/api/status", 2.0) as r:
            st_obj = json.loads(r.read().decode())
        req_cmd = urllib.request.Request(
            f"http://127.0.0.1:{bport}/api/command",
            data=json.dumps({"text": "quota"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _urlopen_smart(req_cmd, 2.0) as rc_resp:
            cmd_obj = json.loads(rc_resp.read().decode())
        check(cmd_obj.get("ok") is True and any("API Quota" in ln for ln in cmd_obj.get("lines", []))
              and st_obj.get("offline_mode") is False,
              "local_srv", f"LocalAgentServer 127.0.0.1:{bport} responded cleanly")
        bad = urllib.request.Request(
            f"http://127.0.0.1:{bport}/api/command", data=b'{"text": "quota"}',
            headers={"Content-Type": "text/plain", "Origin": "http://evil.example"}, method="POST")
        try:
            _urlopen_smart(bad, 2.0).close()
            code = 200
        except urllib.error.HTTPError as exc:
            code = exc.code
        check(code == 403, "local_srv", "rejects cross-site requests")
        check(_cpu_rank(Path("faster-whisper-small")) < _cpu_rank(Path("faster-whisper-large-v3-turbo")),
              "stt_rank", "CPU prefers small over large")
    finally:
        httpd_agent.stop()

    say(f"\n{passed}/{passed + failed} checks passed.")
    return EXIT_RUNTIME if failed else EXIT_OK


def ensure_directories(cfg: AgentConfig) -> None:
    """Create data/ subdirectories next to voice_agent.py."""
    for path in (MODELS_DIR, cfg.logging.log_dir, cfg.browser.profile_dir,
                 cfg.browser.screenshots_dir, DEBUG_DIR):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigError(f"Cannot create folder {path}: {exc}") from exc


def check_dependencies(required: Sequence[tuple[str, str]]) -> Optional[int]:
    """Verify imports and print exact pip install command on failure."""
    missing: list[str] = []
    for mod, pkg in required:
        try:
            importlib.import_module(mod)
        except ImportError:
            if pkg not in missing:
                missing.append(pkg)
        except OSError as exc:
            say_error(f"Could not load '{mod}': {exc}")
            return EXIT_STARTUP
    if not missing:
        return None
    pkgs = " ".join(missing)
    say_error(f"Missing package(s): {', '.join(missing)}\nInstall with:  pip install {pkgs}")
    return EXIT_STARTUP


def missing_model_message(stt: STTConfig) -> str:
    """Clear setup options when no local speech model is present."""
    target = MODELS_DIR / "faster-whisper-small"
    return (
        f"No local speech model in {MODELS_DIR}.\n"
        f'Option A (offline voice): huggingface-cli download Systran/faster-whisper-small --local-dir "{target}"\n'
        f"Option B (zero-RAM cloud voice): set groq key <YOUR_GROQ_KEY> (28/day per key)")


def download_model_cli(choice: str) -> int:
    """Explicit opt-in model installer for data/models/ (never called on normal startup)."""
    import zipfile
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if choice == "en-in":
        url = "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip"
        zpath = MODELS_DIR / "vosk-model-small-en-in-0.4.zip"
        say(f"Downloading Indian English Vosk (~36 MB) to {MODELS_DIR}...")
        with urllib.request.urlopen(url, timeout=60) as resp, zpath.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(MODELS_DIR)
        zpath.unlink(missing_ok=True)
        say("Done: vosk-model-small-en-in-0.4 installed.")
        return EXIT_OK
    repo = "Systran/faster-whisper-base" if choice == "whisper-base" else "Systran/faster-whisper-small"
    target = MODELS_DIR / choice.replace("whisper-", "faster-whisper-")
    if importlib.util.find_spec("huggingface_hub") is None:
        say_error("Install huggingface-hub first: pip install huggingface-hub")
        return EXIT_STARTUP
    from huggingface_hub import snapshot_download
    say(f"Downloading {repo} into {target} (multilingual English + Hindi + Hinglish)...")
    snapshot_download(repo_id=repo, local_dir=str(target))
    say(f"Done: {target.name} installed.")
    return EXIT_OK


def install_signal_handlers(stop_event: threading.Event, logger: logging.Logger) -> None:
    """Handle SIGTERM cleanly."""
    def _handler(signum: int, frame: Any) -> None:
        if not stop_event.is_set():
            stop_event.set()
            raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError, AttributeError) as exc:
        logger.debug("SIGTERM handler unavailable: %s", exc)


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(errors="replace")
            except (ValueError, OSError, AttributeError):
                pass


def _parse_args(argv: Optional[Sequence[str]]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(prog="voice_agent.py", description="Low-RAM multi-Brave voice, offline & API agent Batu.")
    p.add_argument("--text", action="store_true", help="type commands interactively (no mic/STT)")
    p.add_argument("--engine", choices=("auto", "whisper", "vosk", "groq"), default="auto")
    p.add_argument("--language", choices=("auto", "en", "hi"), default="auto")
    p.add_argument("--browser", choices=("auto", "brave", "brave-tor", "chromium"), default="auto",
                   help="browser engine (default auto: uses Brave if installed, Chromium headless/fallback)")
    p.add_argument("--no-lazy-browser", action="store_true",
                   help="start browser immediately on launch instead of waiting for first web command")
    p.add_argument("--offline", action="store_true",
                   help="100%% offline mode: disables all Gemini/Groq API calls (uses local Tier-1, PlanCache & Ollama/local LLM)")
    p.add_argument("--server", action="store_true",
                   help="start built-in local offline control UI & JSON server on http://127.0.0.1:8765")
    p.add_argument("--port", type=int, default=8765, help="port for --server (default: 8765)")
    p.add_argument("--wake-word", default=None, help="optional wake word (default: always listening)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--no-tts", action="store_true", help="disable offline voice replies")
    p.add_argument("--debug-audio", action="store_true", help="save utterances WAV+JSON to data/debug/")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--calibrate", action="store_true", help="calibrate mic noise floor and exit")
    p.add_argument("--download-model", choices=("en-in", "whisper-base", "whisper-small"), default=None,
                   help="manually download a speech model into data/models/ and exit")
    p.add_argument("--doctor", action="store_true", help="run full environment diagnostics")
    p.add_argument("--selftest", action="store_true", help="run 200+ NLU/quota/offline checks and exit")
    p.add_argument("--log-level", default="INFO", type=str.upper,
                   choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"))
    return p.parse_known_args(argv)


def _env_int(env_map: Mapping[str, str], key: str, default: int) -> int:
    val = env_map.get(key) or os.environ.get(key, "")
    try:
        return max(1, int(val)) if val else default
    except ValueError:
        return default


def _build_config(args: argparse.Namespace) -> AgentConfig:
    cfg = AgentConfig()
    env_map = load_env_map(ENV_PATH)
    get_cfg = lambda k, d="": (os.environ.get(k) or env_map.get(k) or d).strip()
    offline_env = get_cfg("OFFLINE_MODE", "0").lower() in ("1", "true", "yes", "on")
    local_url = get_cfg("LOCAL_LLM_URL", cfg.llm.base_url)
    local_model = get_cfg("LOCAL_LLM_MODEL", "")
    pref_models = ((local_model,) + tuple(m for m in cfg.llm.preferred_models if m != local_model)
                   if local_model else cfg.llm.preferred_models)
    browser_mode = args.browser if args.browser != "auto" else (get_cfg("BROWSER_MODE", "auto").lower() or "auto")
    if browser_mode not in ("auto", "brave", "brave-tor", "chromium"):
        browser_mode = "auto"

    cfg = replace(
        cfg,
        stt=replace(cfg.stt, engine=args.engine, language=args.language),
        browser=replace(cfg.browser, headless=bool(args.headless)),
        browser_pool=replace(cfg.browser_pool, mode=browser_mode, lazy_start=not bool(args.no_lazy_browser)),
        llm=replace(cfg.llm, base_url=local_url, preferred_models=pref_models),
        api=replace(
            cfg.api,
            gemini_model=get_cfg("GEMINI_MODEL", cfg.api.gemini_model),
            groq_chat_model=get_cfg("GROQ_CHAT_MODEL", cfg.api.groq_chat_model),
            rpm_limit_per_key=_env_int(env_map, "API_RPM_LIMIT", cfg.api.rpm_limit_per_key),
            daily_limit_per_key=_env_int(env_map, "API_DAILY_LIMIT", cfg.api.daily_limit_per_key),
            offline_mode=bool(args.offline) or offline_env,
        ),
        tts=replace(cfg.tts, enabled=not bool(args.no_tts)),
        wake_word=args.wake_word,
        debug_audio=bool(args.debug_audio),
    )
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Exit codes: 0 clean, 1 runtime error, 2 startup error."""
    if sys.version_info < (3, 10):
        say_error("Python 3.10+ is required.")
        return EXIT_STARTUP
    _configure_console()
    args, unknown = _parse_args(argv)
    cfg = _build_config(args)
    try:
        ensure_directories(cfg)
        logger = setup_logging(cfg.logging, args.log_level)
    except ConfigError as exc:
        say_error(str(exc))
        return EXIT_STARTUP
    install_excepthooks(logger, cfg.logging)
    if unknown:
        logger.warning("Ignoring unknown args: %s", " ".join(unknown))
    stop_event = threading.Event()
    install_signal_handlers(stop_event, logger)

    if args.selftest:
        rc = check_dependencies([("rapidfuzz", "rapidfuzz")])
        return rc if rc is not None else run_selftest(cfg)
    if args.doctor:
        return run_doctor(cfg)
    if args.download_model:
        return download_model_cli(args.download_model)
    if args.list_devices:
        rc = check_dependencies([("sounddevice", "sounddevice")])
        if rc is not None:
            return rc
        import sounddevice as sd
        say(str(sd.query_devices()))
        return EXIT_OK
    if args.calibrate:
        rc = check_dependencies([("sounddevice", "sounddevice"), ("numpy", "numpy")])
        if rc is not None:
            return rc
        cap = AudioCapture(cfg.audio, logger)
        try:
            cap.open()
            res = cap.calibrate(stop_event, show_meter=True)
            say(f"Calibration complete: {res.summary}")
            return EXIT_OK
        finally:
            cap.close()

    keys = APIKeyStore(cfg.api.keys_path)
    quota = QuotaRotator(keys, cfg.api.quota_path, cfg.api.daily_limit_per_key,
                         cfg.api.cooldown_s, rpm_limit=cfg.api.rpm_limit_per_key)
    cache = PlanCache(cfg.api.plan_cache_path, cfg.api.plan_cache_max_entries)
    profiles = ProfileStore(cfg.profile_path, logger)
    prof = profiles.get()
    eff_lang = prof.preferred_language if cfg.stt.language == "auto" else cfg.stt.language

    text_mode = bool(args.text)
    selection: Optional[STTSelection] = None
    if not text_mode:
        use_groq_stt = (not cfg.api.offline_mode and cfg.api.auto_cloud_stt
                        and keys.has_any("groq") and quota.remaining_for("groq") > 0)
        selection = resolve_stt(
            cfg.stt, eff_lang,
            has_groq_key=use_groq_stt,
            groq_model=cfg.api.groq_stt_model,
        )
        if selection is None:
            if cfg.stt.engine != "auto":
                if cfg.stt.engine == "groq":
                    say_error("Groq STT unavailable (offline mode active or no GROQ_API_KEY configured in .env).")
                else:
                    say_error(missing_model_message(cfg.stt))
                return EXIT_STARTUP
            say("Notice: No local voice model in data/models" +
                (" (offline mode active)." if cfg.api.offline_mode else " and no GROQ_API_KEY in .env."))
            say("Tip: Put GEMINI_API_KEY in .env (for 30 RPM planning) or run --download-model whisper-small for offline voice.")
            say("Starting in low-RAM Text + Lazy Brave mode...")
            text_mode = True

    req = [("rapidfuzz", "rapidfuzz"), ("playwright.sync_api", "playwright")]
    if not text_mode:
        req += [("sounddevice", "sounddevice"), ("numpy", "numpy")]
    rc = check_dependencies(req)
    if rc is not None:
        return rc

    bus = EventBus(cfg.logging.log_dir / cfg.logging.events_filename, logger)
    tts = TTSFeedback(cfg.tts, profiles, bus, logger)
    browser = BrowserPoolService(cfg.browser, cfg.browser_pool, logger)
    audio: Optional[AudioCapture] = None
    agent: Optional[VoiceAgent] = None
    tools: Optional[AgentTools] = None
    local_srv: Optional[LocalAgentServer] = None
    try:
        specs = _extra_intent_specs() + build_intent_specs(INTENTS)
        parser = IntentParser(cfg.nlu, specs)
        resolver = SiteResolver(cfg.browser, cfg.nlu)
        llm = HybridPlanner(cfg.llm, cfg.api, keys, quota, cache, logger)
        router = SmartCommandRouter(parser, profiles, llm, logger, keys=keys, quota=quota)
        reg = ActionRegistry(logger)
        tools = AgentTools(browser, cfg, profiles, resolver, build_help_text(specs), llm,
                           lambda msg: (say(msg), tts.speak(msg)), logger,
                           keys=keys, quota=quota, cache=cache)
        tools.register(reg)
        reg.validate([t.name for t in TOOL_SPECS])

        stt_rec: Optional[SpeechRecognizer] = None
        segmenter: Optional[SpeechSegmenter] = None
        if not text_mode and selection is not None:
            if selection.engine == "groq":
                say(f"Voice STT: Groq ({selection.model_name}, 0 MB local RAM, {quota.remaining_for('groq')} req left today)")
                stt_rec = GroqWhisperSTT(cfg.api, cfg.stt, quota, logger)
            elif selection.engine == "whisper":
                say(f"Voice STT: lazy Whisper ({selection.model_dir.name}, auto-unloads after {int(cfg.api.stt_idle_unload_s)}s idle)")
                sel_snap = selection
                stt_rec = LazyUnloadSTT(lambda: build_stt(sel_snap, cfg, logger),
                                        idle_unload_s=cfg.api.stt_idle_unload_s, logger=logger)
                threading.Thread(target=stt_rec.warm, name="stt-warmup", daemon=True).start()
            else:
                say(f"Loading {selection.engine} ({selection.model_dir.name})...")
                stt_rec = build_stt(selection, cfg, logger)
            audio = AudioCapture(cfg.audio, logger)
            audio.open()
            cal = audio.calibrate(stop_event, show_meter=cfg.audio.live_meter)
            vad = build_frame_vad(cfg.vad, cal.noise_floor, logger)
            segmenter = SpeechSegmenter(vad, cfg.vad, cfg.audio.sample_rate)
            say(f"Mic: {audio.device_name} | VAD: {vad.name} | {cal.summary}")

        if cfg.api.offline_mode:
            local_info = llm.detect_any_local() or "none running (Tier-1 + PlanCache + Macros active)"
            say(f"Offline mode ON | Local AI server: {local_info}")
        if cfg.browser_pool.lazy_start:
            say(f"Browser ready (lazy: {browser.default_mode()}; opens on first web command).")
        else:
            say(f"Starting browser ({browser.default_mode()})...")
            browser.start()
        tts.start()
        agent = VoiceAgent(cfg, profiles, bus, router, reg, browser, tts, stop_event, logger)
        tts._on_spoken = agent.note_tts_activity
        if args.server:
            local_srv = LocalAgentServer(agent, browser, quota, cache, llm, stop_event, logger, port=args.port)
            bound = local_srv.start()
            say(f"Offline web console running: http://127.0.0.1:{bound}")
        if text_mode:
            if args.server and not sys.stdin.isatty():
                while not stop_event.is_set():
                    stop_event.wait(0.3)
            else:
                agent.run_text(lambda: input(f"{prof.assistant_name.lower()}> "))
        else:
            assert audio is not None and segmenter is not None and stt_rec is not None
            agent.run_voice(audio, segmenter, stt_rec)
        return EXIT_OK
    except KeyboardInterrupt:
        say("\nShutting down...")
        return EXIT_OK
    except VoiceAgentError as exc:
        logger.error("Failure: %s", exc)
        say_error(str(exc))
        return EXIT_RUNTIME
    finally:
        stop_event.set()
        if local_srv is not None:
            local_srv.stop()
        if tools is not None:
            tools.cancel_timers()
        if agent is not None:
            agent.stop()
        if audio is not None:
            audio.close()
        tts.close()
        browser.stop()
        bus.close()


if __name__ == "__main__":
    raise SystemExit(main())

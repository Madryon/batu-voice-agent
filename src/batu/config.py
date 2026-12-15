"""Typed YAML configuration loader and hardware Eco Mode resolver."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class PathsConfig:
    models_dir: Path = REPO_ROOT / "models"
    db_path: Path = REPO_ROOT / "data" / "batu_memory.db"
    log_dir: Path = REPO_ROOT / "data" / "logs"


@dataclass(frozen=True)
class HardwareConfig:
    eco_ram_threshold_gb: float = 2.0
    cpu_threads: int = 2
    num_workers: int = 1
    onnx_intra_op_threads: int = 2
    onnx_inter_op_threads: int = 1
    below_normal_priority: bool = True


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    chunk_samples: int = 512
    channels: int = 1
    queue_maxsize: int = 64
    highpass_hz: float = 90.0
    target_rms: float = 0.12
    normal_max_gain: float = 14.0
    whisper_max_gain: float = 28.0
    preroll_ms: int = 400


@dataclass(frozen=True)
class VADConfig:
    threshold: float = 0.30
    whisper_threshold: float = 0.22
    silence_ms: int = 550
    min_speech_ms: int = 192
    max_utterance_s: float = 15.0


@dataclass(frozen=True)
class WakeWordConfig:
    enabled: bool = True
    start_asleep: bool = False
    phrase: str = "hey_batu"
    model_name: str = "hey_batu.onnx"
    threshold: float = 0.35
    frame_samples: int = 1280
    cooldown_s: float = 1.5
    pause_during_media: bool = True
    media_guard_pycaw: bool = True


@dataclass(frozen=True)
class STTConfig:
    default_model: str = "base.en"
    eco_model: str = "tiny.en"
    compute_type: str = "int8"
    beam_size: int = 1
    condition_on_previous_text: bool = False
    local_files_only: bool = True
    auto_unload_s: int = 150
    eco_auto_unload_s: int = 90
    command_idle_timeout_s: int = 15
    no_speech_prob_max: float = 0.70
    initial_prompt: str = (
        "hey batu, open gemini, close gemini, open whatsapp, open youtube, open brave, open chrome, "
        "open browser, go to browser and search, open vscode, close vscode, close settings, "
        "close claude, close antigravity, shut down pc, turn off pc, 1828, start typing, stop typing, "
        "whisper mode, confirm, cancel, exit batu"
    )


@dataclass(frozen=True)
class SafetyConfig:
    confirm_timeout_s: float = 15.0
    shutdown_passcode: str = "1828"


@dataclass(frozen=True)
class UIConfig:
    orb_enabled: bool = True
    tray_enabled: bool = True
    chimes_enabled: bool = True
    voice_feedback: bool = True


@dataclass(frozen=True)
class FilesystemConfig:
    index_roots: tuple[str, ...] = ("~/Desktop", "~/Documents", "~/Downloads", ".")
    max_index_files: int = 5000


@dataclass(frozen=True)
class BatuConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    filesystem: FilesystemConfig = field(default_factory=FilesystemConfig)
    app_aliases: Mapping[str, str] = field(default_factory=lambda: {
        "chrome": "chrome.exe",
        "brave": "brave.exe",
        "edge": "msedge.exe",
        "browser": "brave.exe",
        "code": "code",
        "vscode": "code",
        "vs code": "code",
        "vsc": "code",
        "claude": "claude",
        "antigravity": "antigravity",
        "gemini": "gemini",
        "whatsapp": "whatsapp",
        "whatsapp web": "whatsapp",
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "github": "https://github.com",
        "gmail": "https://mail.google.com",
        "notepad": "notepad.exe",
        "explorer": "explorer.exe",
        "terminal": "wt.exe",
        "cmd": "cmd.exe",
        "calculator": "calc.exe",
        "calc": "calc.exe",
        "paint": "mspaint.exe",
        "settings": "ms-settings:",
        "setting": "ms-settings:",
        "keyboard": "osk.exe",
    })
    hotwords: tuple[str, ...] = (
        "hey batu", "open gemini", "close gemini", "open whatsapp", "open youtube",
        "open brave", "open chrome", "open browser", "open vscode", "close vscode",
        "close settings", "close claude", "close antigravity", "close browser",
        "go to browser and search", "turn off pc", "1828", "start typing",
        "stop typing", "whisper mode", "confirm", "cancel", "exit batu",
    )


@dataclass(frozen=True)
class RuntimeProfile:
    eco_mode: bool
    free_ram_gb: float
    stt_model_name: str
    stt_auto_unload_s: int


def _resolve_rel(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def _section(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = data.get(key)
    return val if isinstance(val, Mapping) else {}


def load_config(config_path: Optional[Path] = None) -> BatuConfig:
    """Load config.yaml cleanly into strongly-typed dataclasses."""
    path = (config_path or (REPO_ROOT / "config.yaml")).resolve()
    base_dir = path.parent
    raw: Mapping[str, Any] = {}
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            raw = loaded

    p_raw = _section(raw, "paths")
    paths = PathsConfig(
        models_dir=_resolve_rel(p_raw.get("models_dir", "./models"), base_dir),
        db_path=_resolve_rel(p_raw.get("db_path", "./data/batu_memory.db"), base_dir),
        log_dir=_resolve_rel(p_raw.get("log_dir", "./data/logs"), base_dir),
    )

    hw_raw = _section(raw, "hardware")
    hardware = HardwareConfig(
        eco_ram_threshold_gb=float(hw_raw.get("eco_ram_threshold_gb", 2.0)),
        cpu_threads=max(1, int(hw_raw.get("cpu_threads", 2))),
        num_workers=max(1, int(hw_raw.get("num_workers", 1))),
        onnx_intra_op_threads=max(1, int(hw_raw.get("onnx_intra_op_threads", 2))),
        onnx_inter_op_threads=max(1, int(hw_raw.get("onnx_inter_op_threads", 1))),
        below_normal_priority=bool(hw_raw.get("below_normal_priority", True)),
    )

    au_raw = _section(raw, "audio")
    audio = AudioConfig(
        sample_rate=int(au_raw.get("sample_rate", 16000)),
        chunk_samples=int(au_raw.get("chunk_samples", 512)),
        channels=int(au_raw.get("channels", 1)),
        queue_maxsize=int(au_raw.get("queue_maxsize", 64)),
        highpass_hz=float(au_raw.get("highpass_hz", 90.0)),
        target_rms=float(au_raw.get("target_rms", 0.12)),
        normal_max_gain=float(au_raw.get("normal_max_gain", 14.0)),
        whisper_max_gain=float(au_raw.get("whisper_max_gain", 28.0)),
        preroll_ms=int(au_raw.get("preroll_ms", 400)),
    )

    vad_raw = _section(raw, "vad")
    vad = VADConfig(
        threshold=float(vad_raw.get("threshold", 0.30)),
        whisper_threshold=float(vad_raw.get("whisper_threshold", 0.22)),
        silence_ms=int(vad_raw.get("silence_ms", 550)),
        min_speech_ms=int(vad_raw.get("min_speech_ms", 192)),
        max_utterance_s=float(vad_raw.get("max_utterance_s", 15.0)),
    )

    ww_raw = _section(raw, "wake_word")
    wake_word = WakeWordConfig(
        enabled=bool(ww_raw.get("enabled", True)),
        start_asleep=bool(ww_raw.get("start_asleep", False)),
        phrase=str(ww_raw.get("phrase", "hey_batu")),
        model_name=str(ww_raw.get("model_name", "hey_batu.onnx")),
        threshold=float(ww_raw.get("threshold", 0.35)),
        frame_samples=int(ww_raw.get("frame_samples", 1280)),
        cooldown_s=float(ww_raw.get("cooldown_s", 1.5)),
        pause_during_media=bool(ww_raw.get("pause_during_media", True)),
        media_guard_pycaw=bool(ww_raw.get("media_guard_pycaw", True)),
    )

    stt_raw = _section(raw, "stt")
    stt = STTConfig(
        default_model=str(stt_raw.get("default_model", "base.en")),
        eco_model=str(stt_raw.get("eco_model", "tiny.en")),
        compute_type=str(stt_raw.get("compute_type", "int8")),
        beam_size=max(1, int(stt_raw.get("beam_size", 1))),
        condition_on_previous_text=bool(stt_raw.get("condition_on_previous_text", False)),
        local_files_only=bool(stt_raw.get("local_files_only", True)),
        auto_unload_s=max(10, int(stt_raw.get("auto_unload_s", 150))),
        eco_auto_unload_s=max(10, int(stt_raw.get("eco_auto_unload_s", 90))),
        command_idle_timeout_s=max(3, int(stt_raw.get("command_idle_timeout_s", 15))),
        no_speech_prob_max=float(stt_raw.get("no_speech_prob_max", 0.70)),
        initial_prompt=str(stt_raw.get("initial_prompt", STTConfig.initial_prompt)),
    )

    sf_raw = _section(raw, "safety")
    safety = SafetyConfig(
        confirm_timeout_s=float(sf_raw.get("confirm_timeout_s", 15.0)),
        shutdown_passcode=str(sf_raw.get("shutdown_passcode", "1828")).strip(),
    )

    ui_raw = _section(raw, "ui")
    ui = UIConfig(
        orb_enabled=bool(ui_raw.get("orb_enabled", True)),
        tray_enabled=bool(ui_raw.get("tray_enabled", True)),
        chimes_enabled=bool(ui_raw.get("chimes_enabled", True)),
        voice_feedback=bool(ui_raw.get("voice_feedback", True)),
    )

    fs_raw = _section(raw, "filesystem")
    roots_val = fs_raw.get("index_roots", FilesystemConfig.index_roots)
    filesystem = FilesystemConfig(
        index_roots=tuple(str(r) for r in roots_val) if isinstance(roots_val, (list, tuple)) else FilesystemConfig.index_roots,
        max_index_files=int(fs_raw.get("max_index_files", 5000)),
    )

    aliases_raw = raw.get("app_aliases")
    aliases = (
        {str(k).lower().strip(): str(v).strip() for k, v in aliases_raw.items()}
        if isinstance(aliases_raw, Mapping)
        else dict(BatuConfig().app_aliases)
    )
    hw_words_raw = raw.get("hotwords")
    hotwords = (
        tuple(str(w) for w in hw_words_raw)
        if isinstance(hw_words_raw, (list, tuple))
        else BatuConfig().hotwords
    )
    return BatuConfig(
        paths=paths,
        hardware=hardware,
        audio=audio,
        vad=vad,
        wake_word=wake_word,
        stt=stt,
        safety=safety,
        ui=ui,
        filesystem=filesystem,
        app_aliases=aliases,
        hotwords=hotwords,
    )


def detect_available_ram_gb() -> float:
    """Return available system RAM in GB using psutil."""
    import psutil
    return float(psutil.virtual_memory().available) / (1024.0 ** 3)


def resolve_runtime_profile(cfg: BatuConfig, available_ram_gb: Optional[float] = None) -> RuntimeProfile:
    """Select normal (base.en / 150s) or Eco Mode (tiny.en / 90s) from available RAM."""
    free_gb = detect_available_ram_gb() if available_ram_gb is None else float(available_ram_gb)
    eco = free_gb < cfg.hardware.eco_ram_threshold_gb
    return RuntimeProfile(
        eco_mode=eco,
        free_ram_gb=free_gb,
        stt_model_name=cfg.stt.eco_model if eco else cfg.stt.default_model,
        stt_auto_unload_s=cfg.stt.eco_auto_unload_s if eco else cfg.stt.auto_unload_s,
    )

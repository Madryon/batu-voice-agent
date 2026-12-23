# Batu — Portable Cross-Platform Voice Agent

> [!IMPORTANT]
> **Authorship & Permission Notice — Created by Ankit (`@Madryon`)**
> This repository and software were created by **Ankit (`@Madryon`)** (`https://github.com/Madryon/batu-voice-agent`).
> Please obtain explicit permission from **Ankit** before modifying, redistributing, or republishing this repository. Do not remove credits (`LICENSE`, `NOTICE`).

A modular, offline-first + optional hybrid LLM voice & PC automation agent unified around `"Hey Batu"`, combining OpenJarvis/OpenUltron-style tool orchestration across Windows, macOS, and Ubuntu from a portable USB folder or local install — engineered to stay light (`~51 MB` idle SLEEP footprint, `~171–259 MB` active INT8 STT).

## Memory, CPU & Thermal Architecture

| Mode | Active Components | Target Footprint |
|---|---|---|
| `SLEEP` (Idle) | Passive `openWakeWord` ONNX + Silero ONNX ready, zero busy-wait loops (`sounddevice` callbacks + blocking `queue.Queue.get`) | **< 80 MB RAM**, **< 3% CPU** |
| `COMMAND` / `DICTATION` | Lazy-loaded `faster-whisper` (`compute_type="int8"`, `cpu_threads=2`, `num_workers=1`) + `SymSpell` + SQLite FTS5 | **< 450–550 MB RAM**, **RTF < 0.30** |
| Auto **Eco Mode** (`psutil`) | Engaged automatically if free RAM `< 2.0 GB` -> switches to `tiny.en` INT8 and `90 s` auto-unload (vs `base.en` / `150 s`) | Fits inside tight 8 GB headroom |

- **Audio pipeline (`src/batu/audio/`)**: `90 Hz` IIR high-pass filter strips fan/AC hum, `np.tanh` soft-limiter RMS AGC captures faint whispers safely, `400 ms` `collections.deque` pre-roll preserves soft initial syllables, and spoken **"whisper mode"** drops Silero ONNX VAD threshold from `0.30` -> `0.22` while boosting AGC gain.
- **Process Priority**: Lowers Windows priority to `BELOW_NORMAL_PRIORITY_CLASS` (`hardware.below_normal_priority: true`) so VS Code and 1080p video remain responsive.
- **3-Tier Safety Gate (`src/batu/core/registry.py`)**:
  - **Tier 1 (`SAFE`)**: App open, URL search, folder navigation, FTS5 file search, `git status`, volume/tab navigation.
  - **Tier 2 (`STATE_CHANGING`)**: Close tab, create folder, close app — logged to SQLite audit trail with undo hints.
  - **Tier 3 (`DESTRUCTIVE`)**: `shut down pc`, `restart pc`, `sleep pc`, `lock screen`, `run command <cmd>` — locks state machine into `AWAITING_CONFIRM` (orange orb) for `5 s` and executes **only** on spoken `"confirm"`.

## Repository Layout

```text
batu-voice-agent/
├── config.yaml                  # Thresholds, app aliases, hotwords, Eco Mode limits
├── requirements.txt             # Zero-PyTorch Windows dependencies
├── start_batu.cmd               # Silent one-click pythonw launcher
├── scripts/
│   ├── download_models.py       # One-time downloader into ./models/ (<250 MB)
│   └── benchmark.py             # Offline RTF, idle/peak RAM, CPU & leak profiler
├── src/batu/
│   ├── main.py                  # Hardware detection, thermal priority, daemon lifecycle
│   ├── config.py                # Typed YAML config & Eco Mode resolver
│   ├── core/                    # EventBus, 3-state machine, SQLite FTS5 memory, 3-tier registry
│   ├── audio/                   # HPF + tanh AGC + 400ms pre-roll, ONNX openWakeWord + pycaw guard, Silero VAD
│   ├── stt/                     # Lazy INT8 faster-whisper + idle unload, SymSpell + SQLite learning
│   ├── router/                  # Deterministic regex + rapidfuzz router + 'and then' chaining
│   ├── tools/                   # Clipboard dictation, app/web control, stateful FS nav, power & safe CLI
│   └── ui/                      # pystray icon, static always-on-top status orb, WAV chimes
└── tests/                       # Headless mocked pytest suite
```

## Setup & Offline Usage

1. **Install lightweight dependencies** (no PyTorch / TensorFlow):
   ```powershell
   pip install -r requirements.txt
   ```
2. **One-time offline model setup** (while online, saves strictly into `./models/` under ~125 MB):
   ```powershell
   python scripts/download_models.py
   ```
3. **Switch off Wi-Fi and verify readiness**:
   ```powershell
   set PYTHONPATH=src
   python -m batu.main --dry-check
   ```
4. **Daily silent background launch (Windows)**:
   Double-click or run:
   ```powershell
   start_batu.cmd
   ```
   Tray status orb colors: **Gray** = `SLEEP`, **Green** = `COMMAND`, **Blue** = `DICTATION`, **Orange** = `AWAITING_CONFIRM`, **Red** = `MUTED`.

## 8 GB RAM / Stress Verification

Run the offline benchmark & unit test suite anytime (works even before downloading models via `--mock`, and benchmarks real INT8 inference automatically once `./models/` is populated):

```powershell
python -m pytest -v
python scripts/benchmark.py --cycles 5 --assert-budget
```

To stress test on an 8 GB Windows laptop, open VS Code and play a 1080p YouTube video, check tray **Pause During Media** or launch `start_batu.cmd`, then verify `scripts/benchmark.py` stays well below `550 MB` active RSS (`<80 MB` idle) and `RTF < 0.30`.

## Skydive / Freefall Upgrade Features

Adapted from audited MIT-licensed open-source Skydive implementations (`walidboulanouar/freefall` & `saadkamal/opensky`):

- **Double-Esc Kill Switch & User Input Yield (`src/batu/audio/interrupt.py`, `src/batu/core/safety_gate.py`):** Pressing `Esc` twice within `1.0 s` or saying `"stop"` / `"ruko"` cancels active TTS and multi-step chains immediately; physical mouse/keyboard movement pauses automated clicks.
- **Safety Gate & Secret Redaction (`src/batu/core/redact.py`, `src/batu/core/safety_gate.py`):** Scrubs API keys/JWTs/Bearer tokens from logs and HUD output, folds invisible marks/Cyrillic homoglyphs, blocks pipe-to-shell commands (`curl | bash`, `-EncodedCommand`), and gates irreversible buttons (`Buy`, `Pay`, `Delete`, `भुगतान`, password fields).
- **Numbered UI Control & Dry-Run Preview (`src/batu/tools/screen_inspect.py`):** Say `"show numbers"` / `"numbers dikhao"`, `"click 2"`, `"point to Search"`, or `"dry run click Buy Now"`. Password fields are redacted and never read or exposed.
- **Validated Voice Routines (`src/batu/core/routines.py`):** Say `"save routine morning as open brave and then open youtube"` and `"run routine morning"` (validated against secrets and stored in SQLite).
- **Zero-Dependency OpenAI Realtime & Chat-Supervisor (`src/batu/router/realtime_ws.py`, `src/batu/router/fast_decider.py`):** Pure stdlib RFC-6455 WebSocket support for `gpt-realtime-2.1` + `StreamGuard` chunk deduplication when `OPENAI_API_KEY` is configured, while remaining 100% offline/zero-key by default.
- **Lightweight Stdio MCP Server (`python -m batu.mcp_server`):** Exposes safe screen inspection & non-destructive commands to local AI IDEs with `redact()` and MCP non-escalation enforcement.

## Voice Adaptation, Fumble Recovery & Text Editing

- **Complete Word Backspace & Forward Delete:** Say `"backspace"` (1 letter), `"backspace 3"` (3 letters), `"backspace word"` / `"delete word"` (1 complete word via `Ctrl+Backspace`), `"backspace 3 words"`, `"delete"` / `"press delete"` / `"delete button"` (forward `Delete` key), `"delete line"`, `"delete all"`, or `"enter"` (works in both Command and Dictation modes).
- **Personal Voice Calibration (`scripts/train_voice.py` / `--train-voice`):** Measures your room noise floor (stopping fan hiss hallucinations) and records your real pronunciation of key commands into SQLite + Whisper hotwords (`python scripts/train_voice.py`).
- **Live Self-Correction & Fumble Tolerance:** Say `"no, I said <command>"` right after any misheard phrase to teach Batu in SQLite and execute immediately; `850 ms` VAD headroom + disfluency cleaning handles stutters and mid-sentence pauses (`"uh, open chrome wait no open brave"`).
- **Higher-Accuracy Local Model (Optional):** Download INT8 `small.en` (~244 MB) or multilingual `small` (English + Hindi) with `python scripts/download_models.py --models small.en` and run with `--stt-model small.en`.

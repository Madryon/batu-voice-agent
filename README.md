# Batu — Voice & Multi-Brave Browser Agent

A lightweight, Python-first browser automation agent supporting **English, Hindi (Devanagari & Romanized), and Hinglish**, multi-tab orchestration, isolated **Brave / Brave Private-with-Tor** browser windows, offline LLM servers, and optional quota-aware Gemini/Groq rotation.

## Key Capabilities

- **Low Idle Footprint**:
  - **Lazy browser pool (`BrowserPoolService`)**: Neither Brave nor Chromium launches until your first web/browser command (`--no-lazy-browser` disables lazy start).
  - **Zero-model fallback**: Starts directly in interactive Text + Lazy Brave mode when `data/models/` has no local speech model.
  - **Auto-unloading local STT (`LazyUnloadSTT`)**: Unloads local Whisper weights after idle silence (`stt_idle_unload_s = 180.0`).
- **Multi-Brave & Multi-Tab Control**:
  - Auto-detects installed Brave (`brave` CDP sessions, `brave-tor` via `--tor`, or Playwright Chromium fallback).
  - Supports multiple isolated browser windows (`new brave work`, `open brave tor`, `switch browser work`, `list browsers`, `close browser`) and batch tab commands (`open youtube, github and gmail in new tabs`, `list tabs`, `switch to youtube tab`, `close reddit tab`).
- **Tiered Command Brain**:
  - **Tier 1 / 1.5**: Fast local regex & fuzzy Hinglish/Hindi/English matcher, voice macros (`when I say X do Y` / `jab main 'X' bolun to Y`), and correction memory.
  - **PlanCache (`data/plan_cache.json`)**: Replays previously solved natural-language plans with zero API requests.
  - **Tier 2 (`HybridPlanner`)**: Rotates across `.env` / stored **Gemini** (`gemini-2.5-flash`) -> **Groq** (`llama-3.3-70b-versatile`) -> local **Ollama** (`127.0.0.1:11434`, `keep_alive=2m`, `num_ctx=2048`) -> local **OpenAI-compatible server** (`:8080` / `:1234`) using Python stdlib `urllib` only.
  - **30 RPM & Daily Guard (`QuotaRotator`)**: Tracks a rolling 60-second window (`API_RPM_LIMIT=28` default) and daily per-key limit (`API_DAILY_LIMIT=1500` default), storing only SHA-256 hashes and masked labels in `data/quota_state.json`.
- **100% Offline Mode & Local Control Server**:
  - `--offline` (or `OFFLINE_MODE=1` in `.env`, or `offline mode on`) blocks all external cloud API calls.
  - `--server` starts a built-in localhost web control console (`http://127.0.0.1:8765`).
- **Brave Tor Account Assistant ([brave_agent.py](brave_agent.py))**:
  - Companion script for `brave --tor` sessions with encrypted local `AES-256-GCM` vault (`data/vault.enc`) and explicit pause-and-prompt handling on CAPTCHA/OTP gates.

## Quick Setup

```powershell
pip install -r requirements.txt
python -m playwright install chromium   # optional if Brave is installed
copy .env.example .env                  # add GEMINI_API_KEY / GROQ_API_KEY if using APIs
python voice_agent.py
```

## CLI Flags (`voice_agent.py`)

| Flag | Purpose |
|---|---|
| `--text` | Interactive text command prompt (no microphone/STT) |
| `--offline` | Strict offline mode (disables all Gemini/Groq API calls) |
| `--server [--port 8765]` | Start built-in localhost control UI & JSON API (`127.0.0.1`) |
| `--browser auto\|brave\|brave-tor\|chromium` | Select browser backend |
| `--engine auto\|whisper\|vosk\|groq` | Select speech recognition backend |
| `--doctor` | Inspect Python packages, mic, Brave/Chromium, `.env`, and local LLMs |
| `--selftest` | Run non-interactive NLU, safety, quota, and pool checks |

See [docs/QUICKSTART.md](docs/QUICKSTART.md) and [docs/OFFLINE_SETUP.md](docs/OFFLINE_SETUP.md) for detailed instructions.

# Offline Mode & Local AI Server Guide

Batu supports running without cloud APIs or external internet access.

## 1. Strict Offline Toggle

Launch with `--offline`:

```powershell
python voice_agent.py --offline
```

Or enable permanently in `.env`:

```dotenv
OFFLINE_MODE=1
```

Or toggle dynamically at runtime:

- `offline mode on` / `go offline`
- `offline mode off` / `go online`

When Offline Mode is ON:
- Zero outbound calls are made to Gemini or Groq APIs (for both planning and STT).
- Tier-1/1.5 Hinglish/Hindi/English rules, macros (`learn that ... means ...`), corrections, `PlanCache`, and Brave/Chromium automation run locally.

## 2. Built-in Local Control Server (`--server`)

Start the zero-dependency localhost web dashboard & JSON control API:

```powershell
python voice_agent.py --offline --server --port 8765
```

- Web UI: `http://127.0.0.1:8765/`
- JSON status: `GET /api/status`
- Execute command: `POST /api/command` with `{"text": "open youtube"}`

## 3. Local Offline AI Server (Tier-2 Natural Language Planning)

`HybridPlanner` auto-detects local inference servers on loopback (`127.0.0.1`, bypassing system proxies via `_urlopen_smart`):

### Option A: Ollama (`http://127.0.0.1:11434`)
Recommended for 16 GB RAM hosts (`keep_alive="2m"`, `num_ctx=2048`):

```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:3b
```

### Option B: `llama.cpp` (`llama-server`) or LM Studio (`:8080` / `:1234`)
Any OpenAI-compatible local server responding to `GET /v1/models` and `POST /v1/chat/completions` on `http://127.0.0.1:8080` or `http://127.0.0.1:1234` (or custom `LOCAL_LLM_URL` in `.env`) is automatically detected when running offline.

## 4. Optional Offline Speech Models

Store local STT models inside `data/models/`:

```powershell
# Multilingual (English + Hindi + Hinglish) via faster-whisper
python voice_agent.py --download-model whisper-small

# Fast lightweight Indian English Vosk fallback
python voice_agent.py --download-model en-in
```

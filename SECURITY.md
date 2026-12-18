# Repository Ownership & Security Policy

## Ownership & Permission Notice
This repository was created by **Ankit (`@Madryon`)**.
Unauthorized copying, modification, redistribution, or rebranding without Ankit's explicit permission is prohibited (see `LICENSE` and `NOTICE`).

## Reporting Security Issues & Requesting Access
* Open an authorized request or reach out via GitHub: `https://github.com/Madryon/batu-voice-agent`
* Never commit `.env` API keys, private tokens, local models, or SQLite `.db` files (blocked via `.gitignore`).

## Runtime Safety & Skydive/Freefall Guardrails
* **Credential Redaction (`src/batu/core/redact.py`):** API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`), JWTs, Bearer headers, and URL credentials are scrubbed to `[redacted]` before logs, HUD labels, or MCP responses are emitted.
* **Emergency Kill Switch & User Yield:** Pressing `Esc` twice within `1.0 s` (`KillSwitch`) or saying `"stop"` / `"ruko"` immediately halts speech and pending plans; listen-only `UserInputMonitor` yields clicks whenever real keyboard/mouse input arrives.
* **Command & UI Target Gate (`SafetyGate`):** Blocks piped remote script execution (`curl | bash`, `iwr | iex`, `powershell -EncodedCommand`) and destructive disk wipes; requires confirmation on password fields and irreversible verbs across English, Hindi, and Hinglish; MCP stdio callers cannot invoke shutdown or `raw_cli`.

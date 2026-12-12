# Windows & IDE Quickstart

Both `voice_agent.py` and `brave_agent.py` resolve every runtime path relative to their script directory (`Path(__file__).resolve().parent`), so pressing **Run** in VS Code, PyCharm, or Spyder with no arguments works regardless of your current working directory.

## 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

## 2. Configure `.env` (Optional Cloud API Keys)

Copy `.env.example` to `.env`:

```dotenv
GEMINI_API_KEY=your_key_here
API_RPM_LIMIT=28
API_DAILY_LIMIT=1500
```

- `APIKeyStore` reloads `.env` automatically whenever the file is modified on disk.
- You can also add/rotate keys while running: `set gemini key <KEY>` or `set groq key <KEY>`.
- Inspect quota anytime without revealing secrets: `quota` or `api status`.

## 3. Common Commands

### Multi-Tab & YouTube
- `open youtube` / `यूट्यूब खोलो`
- `open youtube, github and gmail in new tabs`
- `list tabs`
- `switch to youtube tab` / `github tab pe jao`
- `close reddit tab` / `reddit tab band karo`
- `open mrbeast channel` / `play arijit singh songs`

### Multi-Brave & Brave-Tor Sessions
- `new brave work` / `open brave tor`
- `list browsers`
- `switch browser work`
- `close browser work`

### Diagnostics
```powershell
python voice_agent.py --doctor
python voice_agent.py --selftest
```

### Brave Private-with-Tor Credential Agent (`brave_agent.py`)
```powershell
python brave_agent.py --doctor
python brave_agent.py --selftest
```

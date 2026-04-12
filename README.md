# Kotoba-Bridge

Realtime mic + optional speaker-loopback transcription/translation for VRChat, with a desktop UI.

## What it does

- Captures your microphone audio and translates it for VRChat chatbox output.
- Optionally captures Windows speaker loopback audio and translates it to English.
- Shows live transcript/translation panes and mic status in a PySide6 UI.
- Saves OpenAI settings in local `app_config.json` through the UI.

## Requirements

- Python 3.11+ recommended
- Windows 10/11 (speaker loopback path is Windows-focused)
- VRChat running locally (for OSC chatbox output)

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

3. Start the app:

```powershell
python VRC_Realtime_Translation.py
```

4. In the UI, open the **OpenAI** tab:
   - Paste your API key
   - Optionally set translation model, Whisper model, and language hint
   - Click **Save OpenAI settings**

## Run without GUI

```powershell
python VRC_Realtime_Translation.py --no-gui
```

## Security notes

- `app_config.json` is ignored by git; never commit API keys.
- If a key is exposed, rotate it immediately in your OpenAI account.

# VRChat Realtime Translation (OSC)

Realtime mic + optional speaker loopback transcription/translation for VRChat, with a desktop UI.

## What it does

- Captures your microphone audio and translates it for VRChat chatbox output.
- Optionally captures Windows speaker loopback audio and translates it to English.
- Shows live transcript/translation panes and mic status in a PySide6 UI.
- Includes an OpenAI settings tab to save API config in local `app_config.json`.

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
pip install numpy sounddevice soundcard openai python-osc PySide6
```

3. Add your OpenAI settings in the UI:
   - Run the app and open the **OpenAI** tab.
   - Paste your API key.
   - Optionally set translation model, whisper model, and language hint.
   - Click **Save OpenAI settings** (stored in local `app_config.json`).

4. Run:

```powershell
python VRC_Realtime_Translation.py
```

To run without GUI:

```powershell
python VRC_Realtime_Translation.py --no-gui
```

## Security notes

- `app_config.json` is ignored by git; never commit API keys.
- If a key was ever exposed, rotate it immediately in your OpenAI account.

## Publish this project to GitHub

Your current git repository is at `C:/Users/ellih` (home folder).  
For this project, create a **separate repo in this OSC folder**:

```powershell
cd "C:\Users\ellih\OneDrive\Desktop\All Desktop Folders\Creative Projects\Python Projects\VRChat Programs\OSC"
git init
git add .
git commit -m "Initial commit: VRChat realtime translation app"
```

Then create a new empty GitHub repo (web UI), and push:

```powershell
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

If you use GitHub CLI:

```powershell
gh repo create <your-repo-name> --private --source . --remote origin --push
```

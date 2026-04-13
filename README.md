# Kotoba-Bridge

Realtime mic + optional speaker-loopback transcription/translation for VRChat, with a desktop UI.

## What it does

- Captures your microphone audio and translates it for VRChat chatbox output.
- Optionally captures Windows speaker loopback audio and translates it to English.
- Shows live transcript/translation panes and mic status in a PySide6 UI.
- Saves OpenAI settings in local `app_config.json` through the UI.

## Pre-built app (for people who receive a zip)

Use this section if someone gave you a **folder** built with PyInstaller (not the Git repo).

1. **Windows 10 or 11** (the speaker-loopback path is Windows-focused).
2. **Extract the entire zip** to a normal folder (for example Desktop or `C:\Apps\`). The app must stay in one place with **all** files that came with it.
3. Run **`VRC_Realtime_Translation.exe`** inside that folder. Do **not** copy only the `.exe` out of the folder; it needs the DLLs and `_internal` (or equivalent) next to it.
4. **Internet** is required for OpenAI (Whisper + translation).
5. Run **VRChat on the same PC** if you want OSC messages to reach the in-game chatbox.
6. On first run, open the **OpenAI** tab: paste your **API key**, adjust models or language if needed, then **Save OpenAI settings**. Each user keeps their own `app_config.json` beside the executable (nothing is shared between machines).

**You do not need** Python, a virtual environment, or `pip` for a complete pre-built bundle.

**Optional heads-up:** Windows SmartScreen may warn on an app that is not code-signed; you can choose “More info” then “Run anyway” if you trust the source. Antivirus may scan the folder on first launch, which can make the first start slower.

---

## Run from source (developers)

### Requirements

- Python 3.11+ recommended
- Windows 10/11 (speaker loopback path is Windows-focused)
- VRChat running locally (for OSC chatbox output)

### Setup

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

### Run without GUI

```powershell
python VRC_Realtime_Translation.py --no-gui
```

---

## Build and distribute the Windows app (maintainers)

A **single-file** PyInstaller exe (`--onefile`) unpacks the whole bundle into a temp folder on **every** launch. That extra I/O is why that style of exe can feel much slower than `python VRC_Realtime_Translation.py` from a venv.

This repo ships a **one-folder** spec: the exe sits next to its DLLs and does **not** do that full unpack each time. Cold start should be much closer to the command-line run.

1. Install PyInstaller (once per venv):

```powershell
pip install pyinstaller
```

2. From the project root:

```powershell
pyinstaller --noconfirm VRC_Realtime_Translation.spec
```

3. **Test** by running **`dist\VRC_Realtime_Translation\VRC_Realtime_Translation.exe`** (with the whole `dist\VRC_Realtime_Translation` directory intact).

4. **Share with others:** zip the **entire** `dist\VRC_Realtime_Translation` folder (the `.exe` plus every file and subfolder beside it). Recipients follow the **Pre-built app** section at the top of this README.

## Security notes

- `app_config.json` is ignored by git; never commit API keys.
- If a key is exposed, rotate it immediately in your OpenAI account.

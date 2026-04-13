# Kotoba-Bridge

**Speak in one language, show another in VRChat** — or hear game/desktop audio and get English text. Kotoba-Bridge listens to your microphone (and optionally your PC’s speaker output), turns speech into text with OpenAI, translates it, and can send the result to **VRChat’s chatbox** over OSC.

---

## What is this?

Kotoba-Bridge is a **small Windows desktop app** with a simple UI. It’s meant for **VRChat** players who want to:

- **Talk in VRChat in a different language** — for example, you speak English and your chatbox shows Japanese (or whatever target language you choose).
- **Optionally understand other audio on your PC** — for example, speaker/loopback capture can be transcribed and translated to English so you can read it in the app.

Everything heavy (speech recognition and translation) runs through **OpenAI’s API**, so you need an **API key** and an **internet connection**. The app saves your settings in a local file on your computer — it does not upload your key to GitHub if you follow the setup here.

---

## What you need

| | |
|---|---|
| **Windows 10 or 11** | The audio paths used here are built for Windows. |
| **A microphone** | For capturing your voice. |
| **OpenAI API key** | Create one in your [OpenAI account](https://platform.openai.com/). API usage is **paid**; see OpenAI’s pricing. |
| **Internet** | Required while using the app (Whisper + translation). |
| **VRChat (optional)** | Only if you want text sent into the **in-game chatbox** via OSC. VRChat should run on the **same PC** as Kotoba-Bridge. |

---

## The easiest way: use a ready-made build

**If someone shared a zip with you** (or you downloaded a release — see below):

1. **Unzip the whole folder** somewhere easy to find (Desktop or `C:\Apps\` is fine).
2. Open the folder and double-click **`VRC_Realtime_Translation.exe`**.  
   **Important:** Do not move only the `.exe` out of the folder. The other files next to it are required.
3. When the app opens, go to the **OpenAI** tab, paste your **API key**, adjust options if you want, then click **Save OpenAI settings**.
4. Use the rest of the UI to start capturing and translating as described in the app.

You do **not** need to install Python for a complete pre-built zip.

**First-time Windows warning:** If Windows **SmartScreen** says the app is unknown, that’s normal for apps that aren’t code-signed. Only continue if you trust who gave you the file. Use **More info → Run anyway** if you choose to run it. Antivirus may also scan the folder the first time, which can make the first launch feel slow.

---

## Downloading from GitHub (releases)

When the project publishes **GitHub Releases**, look for a **`.zip`** of the built app (often named like the project or `VRC_Realtime_Translation`). Download that zip and follow **The easiest way** above.

**Why isn’t the built app stored inside the Git repository itself?**  
The built folder is **large** (hundreds of megabytes), changes every build, and would make cloning the project slow and awkward. Standard practice is:

- Keep **source code** in the repo (what you’re reading now).
- Attach the **zip of `dist\...`** to a **GitHub Release** when you want to share a version with users.

So: **do not commit the `dist` folder to git** unless you have a very specific reason; use **Releases** for binaries instead.

---

## Run from source (for developers and tinkerers)

Use this if you’re comfortable with a terminal and want to run the Python project directly.

### Requirements

- **Python 3.11+** recommended  
- **Windows 10/11**  
- Same items as in **What you need** (API key, internet, optional VRChat)

### Setup

1. Open PowerShell in the project folder and create a virtual environment:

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

4. Open the **OpenAI** tab, paste your API key, set models/language if you like, then **Save OpenAI settings**.

### Run without the graphical window

```powershell
python VRC_Realtime_Translation.py --no-gui
```

---

## Build the Windows app yourself (maintainers)

This project uses a **one-folder** PyInstaller build: one `.exe` plus supporting files in the same directory. That starts much faster than a **single-file** `--onefile` exe, which unpacks to a temp folder on every launch.

1. In your activated venv:

```powershell
pip install pyinstaller
pyinstaller --noconfirm VRC_Realtime_Translation.spec
```

2. Test by running:

`dist\VRC_Realtime_Translation\VRC_Realtime_Translation.exe`  
(leave the entire `dist\VRC_Realtime_Translation` folder as-is.)

3. To share: zip that **whole folder** and attach it to a **GitHub Release** (or send the zip directly). Point users to **The easiest way** at the top of this README.

---

## Security and privacy

- **`app_config.json`** holds your settings locally and is **not** meant to be committed to git. Never commit API keys.
- If a key ever leaks, **revoke it** in the OpenAI dashboard and create a new one.

<div align="center">

# JARVIS

**A local-first voice assistant for Mac. Say "Hey Jarvis" to chat, open apps, remember things and manage tasks, with speech recognition and the language model running on your own machine.**

![Version](https://img.shields.io/badge/version-1.1-7aa2f7?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![macOS](https://img.shields.io/badge/macOS-14+-000000?style=flat-square&logo=apple&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama-000000?style=flat-square)
![Whisper](https://img.shields.io/badge/STT-Whisper-412991?style=flat-square)
![Local first](https://img.shields.io/badge/local--first-privacy-2ea44f?style=flat-square)
![Tests](https://img.shields.io/badge/tests-287%20passed-2ea44f?style=flat-square)

[Versions](#whats-in-each-version) · [Setup](#setup) · [Usage](#talking-to-jarvis) · [Safety](#safety-model) · [Tests](#tests) · [Troubleshooting](#troubleshooting)

</div>

Speech recognition, wake word, language model, and default Kokoro voice run on your machine. Mac audio playback uses `afplay`; optional Edge TTS remains available.

## Results at a glance

| | |
|---|---|
| **Tests** | **287 passed** (`python -m pytest -q`, about 45 s), including end-to-end conversations with a fake microphone, language model and speaker |
| **Privacy** | Speech recognition, wake word, language model and default voice all run on your machine |
| **Safety** | Risky actions need confirmation, tools are allow-listed and every action is written to an audit log |

The suite cannot judge real audio quality: wake-word accuracy, microphone levels and voice quality have to be tried by ear.

```mermaid
flowchart LR
    M["Microphone"] --> W["Wake word<br/>'Hey Jarvis'"] --> STT["Whisper<br/>speech to text"] --> R{"Command<br/>router"}
    R --> T["Tools<br/>apps, files, terminal"] --> A[("Audit log")]
    C["Confirmation for<br/>anything risky"] -.-> T
    R --> L["Ollama LLM<br/>+ SQLite memory"] --> K["Kokoro TTS"] --> S["Speakers"]
```

## What's in each version

| Version | You get |
| --- | --- |
| v0.1 | Push-to-talk voice loop (`--ptt`) |
| **v0.2** | "Hey Jarvis" wake word, automatic end-of-speech detection, no Enter key, follow-up questions without repeating the wake word, interrupt JARVIS mid-sentence, replies spoken sentence by sentence as they are generated, "Hey Jarvis, open Notes" in one breath |
| **v0.3** | Persistent memory in SQLite: you approve what is saved, and you can list, edit and delete it |
| **v0.4** | Open allowed apps, web search, find/read/search files in approved folders, create files, run allowed commands (like your tests) after you confirm, and an audit log |
| **v0.5** | Agents: task planner, web research with source checking, coding help that drafts and syntax-checks small projects, and a to-do list |
| **v0.6** | Vision: screenshots (only with your yes, deleted afterwards), OCR, questions about what's on your screen or in an image, all with a local model |
| **v0.7** | Smart home: read and control approved devices through Home Assistant |
| **v0.8** | GitHub and ChangeGuard: "analyze my latest pull request", open PRs, project status, optional saved reports |
| **v1.0** | Dashboard: live waveform, conversation, agent activity, memory and task managers, mic mute, in your browser or its own window |
| **v1.1** | Offline Kokoro voice, single-process-safe Mac playback, smaller 8 GB context, more accurate Whisper default, parallel web search, redesigned dashboard, and `.dmg` app builder |

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com/download) (macOS 14 or newer).

```bash
ollama pull qwen2.5:3b

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-wake.txt      # optional, the local "Hey Jarvis" model
pip install -r requirements-voice.txt     # Kokoro offline voice (downloads model/voice data on first use)
pip install -r requirements-app.txt       # optional native app window
cp .env.example .env                      # optional, defaults work

python jarvis.py            # wake word mode (default)
python jarvis.py --ptt      # push to talk: Enter to start, Enter to stop
python jarvis.py --text     # type instead of talk: handy for testing commands
```

macOS will ask for microphone access for Terminal the first time. If `sounddevice` fails to install:
`brew install portaudio`.

## Talking to JARVIS

Say **"Hey Jarvis"** (or press Enter), then speak. After each answer JARVIS keeps listening for
about 8 seconds, so you can just ask a follow-up. Say **"go to sleep"** to return to waiting for the
wake word, and **"goodbye"** to quit. Press Enter, or say "Hey Jarvis", while he is talking to
interrupt. You can also type a message into the terminal at any time.

| Say | What happens | Asks first? |
| --- | --- | --- |
| "Explain machine learning" | Chat with the local LLM | no |
| "What time is it?" | Instant answer | no |
| "Remember that we chose FastAPI for ChangeGuard" | Saves a memory | **yes** |
| "Remember for project ChangeGuard that ..." | Saves a project memory | **yes** |
| "What did we decide about ChangeGuard?" | Searches memory | no |
| "What do you remember?" / "List my memories" | Reads the latest memories | no |
| "Forget memory 2" / "Forget about tea" | Deletes a memory | **yes** |
| "Change memory 2 to ..." | Edits a memory | **yes** |
| "Forget everything" | Erases all memories | **yes, say "yes, delete everything"** |
| "Open VS Code" / "Launch Chrome" | Opens an allowed app | no |
| "Search the web for Python frameworks" | Opens a Google search | no |
| "Open github.com" | Opens that site in your browser | no |
| "Find my latest project report" | Searches file *names* in approved folders, newest first | no |
| "Search my project files for authentication" | Searches file *contents* | no |
| "Read the file notes.txt" | Reads it and the LLM summarises it | no |
| "Create a file called todo.txt with buy milk" | Creates it in the workspace folder | **yes** |
| "Delete the file todo.txt" | Moves it to a trash folder (workspace only) | **yes, say "yes, delete it"** |
| "Run my tests" | Runs the test command in the project folder, explains failures | **yes** |
| "Run command git status" | Runs an allowed command | **yes** |
| "Make a plan to launch my website" | Drafts 3 to 6 steps; offers to save them as tasks | **yes, to save** |
| "Add a task to email the landlord" / "What are my tasks?" / "Complete task 2" | To-do list | no (deleting a task asks) |
| "Research solar panels" | Reads up to 3 public web pages and summarises them, saying which sources | no |
| "Create a calculator app" / "Write a python script that ..." | Drafts files, syntax-checks and repairs them, never runs them | **yes, before saving to the workspace** |
| "What's on my screen?" / "Read my screen" / "Look at my screen and explain this error" | Takes a screenshot, analyses it locally, deletes it | **yes, every time** |
| "Describe the image holiday beach" | Looks at an image in your approved folders | no |
| "Turn on the desk light" / "Turn off the fan" / "Set the desk light to 40 percent" | Controls an approved device | no (lights, switches, fans, scenes) |
| "Set the thermostat to 22" / "Open the garage door" | Controls climate or covers | **yes** |
| "Is the front door locked?" / "What's the living room temperature?" | Reads an approved device | no |
| "What devices can you control?" / "Discover devices" | Lists approved devices / counts unapproved ones | no |

Commands are matched with plain rules, not by the LLM, so they're fast and predictable.

## Setting up the newer features

**Agents (v0.5)** work out of the box. For better code drafting you can `ollama pull qwen2.5-coder:3b`
and set `JARVIS_CODE_MODEL=qwen2.5-coder:3b`. Research uses DuckDuckGo and Wikipedia with no key.
It only fetches public web pages (addresses on your own network are blocked), and page text is treated
as untrusted data.

**Vision (v0.6)**
1. `ollama pull qwen2.5vl:3b` (about 3 GB; it is unloaded right after each use to save RAM).
2. System Settings → Privacy & Security → **Screen Recording** → turn on Terminal, then restart Terminal.
3. Optional sharper OCR: `brew install tesseract` and `pip install pytesseract pillow`. Without it the vision model reads the text.

**Smart home (v0.7)** needs a running [Home Assistant](https://www.home-assistant.io/installation/)
with your devices added (a Raspberry Pi or Home Assistant Green is typical; Docker Desktop on the Mac also works).
Don't have one? Home Assistant's built-in "Demo" integration gives you fake lights and sensors to try this out.
1. In Home Assistant open your profile (bottom left) → **Security** → **Long-lived access tokens** → *Create token*.
2. Put these in `.env` (never paste the token in chat or commit it):
   ```
   HA_URL=http://homeassistant.local:8123
   HA_TOKEN=the-long-token
   ```
3. Run `python jarvis.py --ha-discover` to list your devices as ready-to-paste lines, then approve the ones you want:
   ```
   JARVIS_HA_ENTITIES=desk light=light.desk_lamp;bedroom fan=fan.bedroom;thermostat=climate.living_room
   ```
Only devices on that list can be read or controlled, and only lights, switches, fans, scenes, thermostats
(temperature range limited) and covers can be controlled. Locks, alarms, scripts and automations are
read-only or off limits. Thermostats and covers (garage doors) ask for a yes first.

**GitHub and ChangeGuard (v0.8)**
1. Add the repositories JARVIS may read to `.env`: `JARVIS_GITHUB_REPOS=changeguard=yourname/changeguard`.
2. Public repos work with no token. For private repos create a **fine-grained token with read-only access**
   (GitHub → Settings → Developer settings → Fine-grained tokens: Pull requests, Contents, Checks, Metadata → Read) and put it in `.env` as `GITHUB_TOKEN`. JARVIS only ever sends GET requests; it can't comment, merge or push.
3. Say: *"analyze my latest pull request"*, *"review pull request 12 in changeguard"*, *"list my open pull requests"*, *"project status"*.
   JARVIS scores the risk (size, sensitive files like auth/CI/migrations/dependencies, missing tests, CI state, and possible leaked secrets, which are never read aloud) and offers to save a full report in your workspace's `reports` folder after you say yes.
4. **ChangeGuard (optional).** JARVIS talks to ChangeGuard through one small interface, `ChangeGuardClient` in `jarvis_core/github.py`. Set `CHANGEGUARD_URL` (and `CHANGEGUARD_TOKEN`) and it will:
   ```
   POST {CHANGEGUARD_URL}/analyze      Authorization: Bearer <token>
   {"repo": "owner/name", "pull_request": 42, "url": "https://github.com/owner/name/pull/42"}
   -> {"risk": "low|medium|high", "summary": "one or two sentences", "findings": [{"title": "...", "severity": "...", "file": "..."}]}
   ```
   If your real API differs, change `ChangeGuardClient.analyze` (about 15 lines); the tests use a stand-in server with exactly this shape. The final risk is the higher of ChangeGuard's and the built-in checks. If ChangeGuard is down JARVIS says so and uses the built-in checks.

**Dashboard (v1.0)**
```bash
python jarvis.py --dashboard        # opens your browser
pip install -r requirements-app.txt && python jarvis.py --app   # its own desktop window
```
Or double-click **Start JARVIS.command** (first time: right-click → Open). The v1.1 app build command is documented below. The dashboard shows the live microphone waveform, the conversation, an activity feed of what JARVIS did
(from the audit log), and lets you add, edit and delete memories and tasks, mute the microphone, stop JARVIS mid-sentence and answer yes/no
questions with buttons. It is a local web page served on `127.0.0.1` only, protected by a random token in the launch link, with Host/Origin
checks. It never shows secrets, only "set" or "not set". Muting the mic delivers silence, so nothing is heard or recorded; say "mute the microphone"
or press the button, and unmute from the button or by typing `unmute`.

**Web lookups.** Price, news, weather and spec questions are answered from the live web, never from the model's memory.
Price questions are read straight off search results and shop pages, and each price is spoken with its website; no model is asked for a number.
With no setup JARVIS tries DuckDuckGo, then Bing (free scraping, which sites sometimes block). For reliable results add ONE free key to `.env`:
`BRAVE_API_KEY` (brave.com/search/api) or `TAVILY_API_KEY` (tavily.com). Test it any time: `python jarvis.py --search-test "price of samsung s26 in india"`.
If nothing is found JARVIS says so plainly instead of guessing.

## Safety model

* **The LLM can only talk.** It never runs tools. Only your own words are matched to commands, so
  text inside a file, web page or command output cannot trigger anything. File text and command
  output are passed to the LLM wrapped as untrusted data.
* **Allowlists:** apps (`DEFAULT_APPS` + `JARVIS_APPS`), folders (`JARVIS_ALLOWED_DIRS`), commands
  (`DEFAULT_COMMANDS` + `JARVIS_ALLOWED_COMMANDS`). Anything else is refused and logged.
* **Terminal:** no shell is ever used (`shell=False`). Chaining and redirection (`; | & > $ \``)
  are rejected. Only a few safe flags are accepted, and a handful (`-c`, `-p`, `--output`, ...) are
  blocked. Secrets (anything named `*KEY*`, `*TOKEN*`, `*SECRET*`) are removed from the command's
  environment. Commands have a timeout.
* **Files:** reads are limited to approved folders (symlinks that escape are blocked). `.env`, SSH
  keys, `*.pem`, credentials files and similar are never listed, searched or read. JARVIS can only
  create and delete inside the workspace folder, never overwrites, and "delete" moves files to
  `data/trash/`, so nothing is lost permanently.
* **Confirmations:** anything that changes something needs a yes. Deletions need "yes, delete it".
  Any other reply cancels, and an unanswered request expires after 60 seconds.
* **Audit log:** every action and outcome is written to `data/audit.log` as JSON lines (never file
  contents). View it with `python jarvis.py --audit`. List memories with `--memories`.
* **Agents:** they draft and check, they never execute. Generated code is syntax-checked and only written
  after your yes, into a new folder inside the workspace, and it is never run. Web research only fetches
  public pages and cannot be redirected to your local network.
* **Screenshots** need a spoken or typed yes every single time, are analysed on this Mac, and are deleted afterwards.
* **Smart home:** the Home Assistant token lives only in `.env`. It is never logged, never shown in errors,
  and removed from the environment of any command JARVIS runs. Audit entries hold the device and service, not the token.
* **Microphone:** it is only used while JARVIS runs. Ctrl+C stops everything.

## Settings

Everything is in `.env` (see `.env.example`). Useful ones: `JARVIS_VISION_MODEL`, `HA_URL`, `JARVIS_HA_ENTITIES`, `WHISPER_MODEL`, `JARVIS_MODEL`,
`TTS_ENGINE` (`edge`, `say` or `none`), `WAKE_THRESHOLD`, `BARGE_IN`, `JARVIS_ALLOWED_DIRS`,
`JARVIS_GITHUB_REPOS`, `GITHUB_TOKEN`, `CHANGEGUARD_URL`, `DASHBOARD_PORT`, `JARVIS_PROJECT_DIR` (point it at your ChangeGuard repo so "run my tests" tests that), `JARVIS_APPS`.

Model sizes by RAM: 8 GB `qwen2.5:3b` + `small.en` + 2048 token context; 16 GB can use a larger model/context. Run `python jarvis.py --check` for dependency/model setup checks (plus the Mac-only manual trials it cannot automate). To check the current timing breakdown, run `python jarvis.py --bench`. To compare installed local models on 20 fixed questions (no models are downloaded), run `python jarvis.py --model-bench`. Run `python jarvis.py --mic-test` for microphone level, wake detection and transcription diagnostics.

**Voice and Mac app (v1.1).** Kokoro is the default offline neural voice (`JARVIS_VOICE=af_heart`). First use downloads its model assets. Run `python jarvis.py --voice-samples` to hear `af_heart`, `af_bella` and `am_michael`, then set your choice in `.env`. For the lighter Piper voice install Piper separately, set `TTS_ENGINE=piper` and `PIPER_MODEL=/path/to/voice.onnx`; Kokoro falls back to configured Piper, then macOS speech. `edge`, `say` and `none` remain selectable. All audio playback uses `afplay`, avoiding the old pygame audio-device lockup. Sentence streaming already overlaps model generation with synthesis/playback. Web search providers run concurrently. The dashboard follows your Mac's light or dark appearance and only animates while there is something to show.

On macOS, install dependencies in the project environment, then build the app and disk image with `bash scripts/make_app.sh`. It creates `~/Applications/JARVIS.app`, a runtime copy in `~/Library/Application Support/JARVIS/runtime`, and `JARVIS-v1.1.dmg`; drag the app into Applications from the mounted image. The app opens a native WebKit window and runs the local backend, restarting it if it exits with an error (after three failed starts in a row it stops and shows an alert). Its database and logs live in `~/Library/Application Support/JARVIS/data`. The DMG is configured for the account and Mac that built it, so build it on the Mac that will run it. The app is unsigned, so macOS may require right-click → Open the first time. The existing user-approval safeguards apply inside the app too.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers the command router, safety rules, memory, tool allowlists, recording/VAD logic,
wake phrase matching, the real openWakeWord model loading, barge-in, the agents (with a stand-in web),
vision (with a stand-in `screencapture` and vision model), smart home (against a stand-in Home Assistant
server over real HTTP), GitHub and ChangeGuard (stand-in servers over real HTTP), the dashboard (real HTTP server: auth, Host/Origin checks, memory/task APIs, live events), and scripted end-to-end conversations with a fake mic, LLM and speaker. It cannot judge real-world audio quality: wake-word
accuracy, microphone levels and voice quality need to be tried by ear on your Mac.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `Can't reach Ollama` | Open the Ollama app, or run `ollama serve`. |
| `Model ... not found` | `ollama pull qwen2.5:3b` |
| It wakes by accident or from its own voice | Use headphones, raise `WAKE_THRESHOLD` / `BARGE_IN_THRESHOLD`, or set `BARGE_IN=false`. |
| It doesn't wake up | Lower `WAKE_THRESHOLD` to 0.3, speak clearly, or set `WAKE_ENGINE=whisper`. |
| Cuts me off or waits too long | Adjust `END_SILENCE_S` (1.0 default). Raise `VAD_MIN_RMS` in noisy rooms. |
| Doesn't hear me at all | System Settings → Privacy & Security → Microphone → enable Terminal. `python -m sounddevice` lists devices; set `INPUT_DEVICE`. |
| No voice | Install `requirements-voice.txt` for Kokoro, or set `TTS_ENGINE=say` to use macOS speech. `TTS_ENGINE=edge` needs internet. |
| "I'm not set up to open X" | Add it to `JARVIS_APPS` in `.env`. |
| "The screenshot failed" | Turn on Screen Recording for Terminal (see above) and restart Terminal. |
| "The vision model isn't installed" | `ollama pull qwen2.5vl:3b` |
| "I can't reach Home Assistant" | Check `HA_URL` in a browser; make sure the Mac and Home Assistant are on the same network. |
| "rejected my access token" | Create a new long-lived token and update `HA_TOKEN`. |
| "isn't one of my approved devices" | Add it to `JARVIS_HA_ENTITIES` (`python jarvis.py --ha-discover` shows the ids). |
| "GitHub rejected my token" | Create a new read-only token and update `GITHUB_TOKEN`. |
| "isn't one of my approved repositories" | Add it to `JARVIS_GITHUB_REPOS`. |
| Dashboard link doesn't open | Copy the `Dashboard:` URL printed in Terminal into your browser. If the port is busy JARVIS tries the next ones. |
| Cloud 402 error | Ollama Cloud needs credits. Remove `OLLAMA_API_KEY` to stay local and free. |

## Roadmap

v1.1 targets offline neural speech and a native Mac window. Real-device timing, stability, voice quality and memory acceptance checks must be run on the target Mac with `python jarvis.py --check`, `--bench`, `--mic-test` and a 30-minute session. The app and DMG are unsigned; signing/notarization and additional voice profiles remain future work.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Macharla Naga Manoj Reddy.

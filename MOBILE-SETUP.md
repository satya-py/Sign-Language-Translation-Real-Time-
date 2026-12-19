# Mobile integration: first-time setup and everyday use

This machine had no mobile toolchain. What was installed during this session,
and how to rebuild/run everything for the demo:

| Piece | Where it lives | Why |
|---|---|---|
| JDK 17 (Temurin zip) | `d:\Anadir Coding\Projects\HackwithAditya\tools\jdk-17...` | Gradle 7.5 cannot run on the installed Java 25 |
| Android SDK | `C:\Users\user\AppData\Local\Android\Sdk` | platforms;android-33, build-tools 33.0.2, platform-tools (adb) |
| Python 3.11 venv | `Sign-Language-Translation-Real-Time-\isl-translator\mobile\.venv` | MediaPipe 0.10.14 / eventlet need <=3.11; the system Python is 3.14 |
| uv | user scripts (installed with `py -m pip install uv`) | created the 3.11 venv without installing Python by hand |

## What the integration is

Two repositories, one app:

- `Sign-Language-Translation-Real-Time-` — the SignBridge backend and ML
  pipeline (unchanged), plus a **new mobile bridge**:
  `isl-translator/mobile/app_server.py`, a Socket.IO server speaking the Synaera
  app's exact event protocol while running our recognition pipeline.
- `Synaera-TeamSemaphore` — the Android app, minimally changed:
  the server address (once hardcoded to their dead Azure VM) is now saved in
  the app and editable on the **Profile** screen (Translation server section),
  and the socket client rebuilds itself when the address changes. Everything
  else - camera streaming, chat, video upload, TTS - is untouched.

Recognition flows: phone camera -> `receiveImage` events (JPEG frames,
~10 fps) -> our MediaPipe Holistic + SignSpotter + `signs.pt` (87 ISL signs) ->
gloss tokens stream back as captions -> after a signing pause (or when
recording stops) a full English sentence is sent back. Gallery videos go frame
by frame through `receiveVideoStream` and come back as a transcript the app
polls for. Sentences use the same rule grammar (and optional Groq/Anthropic LLM
when a key is in the environment) as the web app.

## Everyday commands

### 1. Start the translation server (before opening the app)

```powershell
cd "d:\Anadir Coding\Projects\HackwithAditya\Sign-Language-Translation-Real-Time-\isl-translator\mobile"
.venv\Scripts\python.exe app_server.py
```

It prints the model it loaded ("N signs") and then serves on 0.0.0.0:5000.
Optional: `$env:GROQ_API_KEY="..."` before launching for LLM sentences.

### 2. Build / install the Android app

```powershell
cd "d:\Anadir Coding\Projects\HackwithAditya\Synaera-TeamSemaphore\Android App"
.\gradlew.bat assembleDebug
```

`gradle.properties` pins Gradle to the JDK 17 under `..\tools`, and
`local.properties` points at the SDK above - both were set during setup.

Install on a phone (USB debugging on, phone plugged in, `adb devices` lists it):

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r "app\build\outputs\apk\debug\app-debug.apk"
```

Or copy that APK to the phone and open it. First launch shows the onboarding
screens; register any account (it is stored locally in the app's database).

### 3. Connect the app to the server

- **Emulator**: keep the default `10.0.2.2` / `5000` on the Profile screen.
- **Physical phone (same Wi-Fi)**: run `ipconfig`, take the PC's IPv4 address,
  put it in the Profile screen with port `5000`, and tap **Save server**. The
  first time, allow Python through Windows Defender Firewall for private
  networks (a popup appears when the server starts, or add the rule manually).

Signing tips for good recognition (they match how the model was trained): sit
back far enough that shoulders and both hands stay in frame, keep steady light,
and pause about two seconds to close a sentence.

### 4. Sanity checks

```powershell
# backend speaks, model loaded (the web API still runs alongside if needed)
curl http://127.0.0.1:5000/     # socket server prints its own startup banner instead

# wire-level test of everything the app sends, no phone required
cd "...\isl-translator\mobile"
.venv\Scripts\python.exe app_server.py --ip 127.0.0.1 --port 5055   # terminal 1
.venv\Scripts\python.exe self_test.py --url http://127.0.0.1:5055   # terminal 2
```

## If the machine is ever reset

1. JDK 17: download the Temurin 17 zip from
   https://api.adoptium.net/v3/binary/latest/17/ga/windows/x64/jdk/hotspot/normal/eclipse ,
   extract under `..\tools`, and set `org.gradle.java.home` in
   `Android App\gradle.properties` to that folder (forward slashes).
2. Android SDK: download
   https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip ,
   extract to `C:\Users\user\AppData\Local\Android\Sdk\cmdline-tools\latest`,
   then with `JAVA_HOME` pointing at the JDK run:
   `sdkmanager.bat --sdk_root=<sdk> "platform-tools" "platforms;android-33" "build-tools;33.0.2"`
   (accept the licences when prompted). Keep `local.properties` as it is now.
3. Python venv: `py -m pip install uv`, then in `isl-translator\mobile`:
   `uv venv .venv --python 3.11` and
   `uv pip install -r requirements.txt --python .venv\Scripts\python.exe`.
   The requirements file pins mediapipe 0.10.14 for Linux/Docker and 0.10.21 on
   Windows (0.10.14 has no Windows wheel); torch is the CPU build.
4. Optional IDE: install Android Studio and open the `Android App` folder; the
   SDK location above is what Studio will find in `local.properties`.

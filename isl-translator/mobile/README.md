# SignBridge mobile server

The bridge that lets the Synaera Android app use this project's recognition
pipeline. The app keeps its own UI, camera streaming, chat and video-upload
screens exactly as they are; the server it talks to becomes this one, and the
translations it receives become ours: MediaPipe Holistic landmarks -> the
`SignSpotter` segmentation -> the `signs.pt` classifier (87 signs, 93% on
held-out takes) -> the same sentence builder the web app uses (rule grammar,
plus an LLM when a key is set).

```
Android app (unchanged protocol)          this server                    our pipeline
---------------------------              ------------                    -----------
receiveImage(jpeg,"onResponse")  --->  app_server.py  --->  live/record.landmarks_to_row
stopRecord("onResponse")         --->                      live/live_demo.SignSpotter
receiveVideoStream(jpeg,total)  --->                      live/live_demo.Recogniser
checkTranscript("onTranscript...")--->                     live/sentence.build
```

Answers flow back on the events the app already listens for:

- `onAuthentication` -> `true` (any credentials; accounts stay local to the app)
- `onResponse` -> `{"result": "<sign token>", "isGloss": true}` while signing,
  then `{"result": "<English sentence>", "isGloss": false}` when the sentence
  closes (a pause in signing, or the record button stopping it)
- `onTranscriptGenerated` -> `""` while a gallery video is still translating,
  then the finished transcript

The socket stack is pinned to `python-socketio` 4.x / `python-engineio` 3.x on
purpose: the app's `io.socket:socket.io-client:1.0.0` speaks the engine.io v3
protocol, and only that legacy generation of the server answers it.

## Running it

```powershell
cd "d:\Anadir Coding\Projects\HackwithAditya\Sign-Language-Translation-Real-Time-\isl-translator\mobile"

# once: Python 3.10/3.11 venv (uv fetches the interpreter itself)
uv venv .venv --python 3.11
uv pip install -r requirements.txt --python .venv\Scripts\python.exe

# every time: serve on 0.0.0.0:5000, the port the app defaults to
.venv\Scripts\python.exe app_server.py

# other useful forms
.venv\Scripts\python.exe app_server.py --ip 127.0.0.1 --port 5055
.venv\Scripts\python.exe app_server.py --no-llm          # rule sentences only
.venv\Scripts\python.exe app_server.py --threshold 0.4 --pause 1.5
```

It reads `../backend/data/settings.json` for the threshold, the sentence pause
and the LLM switch, so the web app's Settings page keeps steering this server
too; the CLI flags override it for a run. Optional `GROQ_API_KEY` /
`ANTHROPIC_API_KEY` environment variables enable LLM-polished sentences, exactly
as for the web backend.

## Proving it works without a phone

`self_test.py` plays the app's role over the real socket, including the video
upload and transcript polling:

```powershell
# terminal 1
.venv\Scripts\python.exe app_server.py --ip 127.0.0.1 --port 5055
# terminal 2
.venv\Scripts\python.exe self_test.py --url http://127.0.0.1:5055
```

It streams blank frames (so no signs are expected - the point is that every
event is answered without crashing), uploads a 3-frame "video", and ends by
printing the transcript the app would have stored. Finishing with `PASS` means
the wire contract is intact.

## Pointing the app at it

The app's Profile screen has a **Translation server** section (IP and port,
saved instantly). Out of the box it holds `10.0.2.2:5000`, which is how the
Android emulator reaches this machine; for a physical phone on the same Wi-Fi,
run `ipconfig`, take this PC's IPv4 address, put that in the app instead, and
allow inbound Python on port 5000 in Windows Defender Firewall the first time.

## Differences from the original Synaera server

- Signs are ours (ISL vocabulary, ~87 signs) rather than their 13 ASL actions,
  and sentences come from our grammar/LLM rather than their seq2seq model.
- Session state (tracker, spotter, glosses, video frames, transcript) is kept
  per socket session instead of in module globals, so two phones can be
  connected at once without sharing a sentence.
- Their `ImageServer.py` cannot even be imported as shipped (the
  `dummyUserDB` dict literal is missing commas - a SyntaxError). This server
  replaces it; nothing in their folder needs to run.
- Video translation runs on its own thread with its own MediaPipe graph, the
  same pattern as the web backend's `POST /api/video`, because MediaPipe
  trackers are bound to the thread that built them.

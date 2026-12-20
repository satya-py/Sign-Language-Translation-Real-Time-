# SignBridge AI — Live ISL Translator (Phase 2)

Real-time Indian Sign Language recognition from a webcam, English sentence
reconstruction via Groq, a four-language interface (English / हिन्दी / தமிழ் /
తెలుగు) with translated sentences, and Edge neural-text-to-speech voices for
every language. Built for a bedside doctor–patient conversation demo.

```
webcam ──► MediaPipe Holistic ──► SignSpotter ──► SignNet ──► Groq sentence
           (pose + 2 hands)       (cuts each     (classifier   (ISL order →
                                   sign out)      + "idle")     English)
                 │                                                │
                 └── fingerspelling mode: action.h5 (A–Z, 0–9)   │
                                                                  ▼
                     language switch: UI + sentence translation (Groq)
                                                                  │
                     Edge TTS voices: en/hi/ta/te ─────────────────┘
```

## One-command setup and run

From this folder (`isl-translator/live`), on a clean Windows machine with
Python 3.11+ and the model files present (see “Repository layout”):

```powershell
.\start.ps1            # creates .venv, installs requirements.txt, starts the server
.\start.bat            # same thing, double-clickable
.\start.ps1 -RunTests  # runs the offline test suite with coverage first
.\start.ps1 -Port 8000 # choose the port (default 8000)
```

`start.ps1` opens the browser at `http://127.0.0.1:<port>` and starts uvicorn
with the demo settings (`--threshold 0.50 --pause 1.8`). First run downloads
about 2 GB of ML wheels; afterwards startup takes about a minute of model
warm-up. Model files it verifies before starting: `models/signs.pt` (here) and
`../fingerspell/action.h5`.

Manual equivalent, for example inside the team venv (`D:\sbvenv`):

```powershell
D:\sbvenv\Scripts\Activate.ps1
python server.py --host 127.0.0.1 --port 8000 --threshold 0.50 --pause 1.8
```

Pages: `/` translator (camera, glosses, final sentence, doctor reply) and
`/learn` every known sign as a reference clip.

## Environment variables

Create `.env` here (a template is in `.env.example`; `start.ps1` copies it
automatically on first run):

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | for translations | Sentence reconstruction and Hindi/Tamil/Telugu translations. Without it the app still runs: English only, sentences from the offline rules engine. |
| `GROQ_MODEL` | no | Groq model override (default `openai/gpt-oss-120b`). |
| `EDGE_TTS_VOICE_GENDER` | no | `male` switches all speech voices to Prabhat/Madhur/Valluvar/Mohan. |
| `EDGE_TTS_VOICE_<LANGUAGE>` | no | Pin one voice, e.g. `EDGE_TTS_VOICE_TAMIL=ta-IN-ValluvarNeural`. |

## Tests (one command, offline)

```powershell
python -m pytest          # from isl-translator/live
```

The suite needs no camera, no API key and no internet: Groq calls are
monkeypatched, Edge TTS synthesis is faked with files, and camera frames are
blank. `pytest.ini` enforces the Phase-2 gate: coverage of
`server.py`, `translation.py`, `tts.py`, `groq_sentence.py` and `sentence.py`
must stay at or above 60% (measured on the delivery machine: **70.6%**,
69 tests passing, 1 browser E2E test skipped by default).

What is covered:

- `tests/test_translation.py` — language validation, English pass-through,
  per-language Groq prompting, sentence/batch caches, strict-JSON answer
  parsing, and the “a failed batch keeps English, no fan-out” degradation.
- `tests/test_tts.py` — voice selection incl. env overrides, mp3 caching
  (Edge hit exactly once), temp-file cleanup, failure reporting.
- `tests/test_groq_rules.py` — name/order rule checks, retry-once logic,
  HTTP/network/empty-answer error paths — all offline.
- `tests/test_sentence_rules.py` — 35 exact-sentence expectations plus
  “no sign is ever dropped” checks over the tricky sequences.
- `tests/test_server_api.py` — every Phase-2 endpoint (`/translate`,
  `/translate-batch`, `/tts`), validation branches, 502 behaviour, and the
  sentence helpers (`make_sentence`, fingerspelled-name handling).
- `tests/test_frontend_assets.py` — the i18n dictionary and both pages stay in
  sync: every referenced key exists with all four languages, the switcher and
  TTS wiring are present, and the deliberate “glosses/vocab stay English”
  contract is asserted.
- `tests/test_integration_flow.py` (marked `integration`) — the main user flow
  twice: a full websocket session (connect, switch mode, stream blank frames,
  malformed payload resilience, finish, clear) and the uploaded-clip flow
  (`POST /video` → glosses/sentence/segments JSON).
- `tests/test_e2e_browser.py` — optional Playwright walk of the real UI
  (language switch to Hindi, translated labels, doctor-reply panel, learn
  page). Enable against a running server:

  ```powershell
  $env:E2E_BASE_URL = "http://127.0.0.1:8000"
  python -m pytest tests/test_e2e_browser.py -q     # needs `pip install playwright` + `playwright install chromium`
  ```

## Performance evidence (latency budget: 300 ms)

One command boots a real server on port 8010 and measures every interaction
the browser performs:

```powershell
python perf_check.py          # offline-safe: page, statics, translate, batch, cached TTS, websocket frames
python perf_check.py --full   # also times the first network translation (informational)
```

`perf_report.json` is rewritten on every run. Latest run (delivery machine,
20 samples each):

| Check | median | p95 | max | budget | result |
|---|---|---|---|---|---|
| GET / (translator page) | 1.1 ms | 2.0 ms | 2.1 ms | 300 ms | PASS |
| GET /static/i18n.js | 1.1 ms | 1.5 ms | 1.9 ms | 300 ms | PASS |
| POST /translate (english) | 0.7 ms | 0.9 ms | 1.7 ms | 300 ms | PASS |
| POST /translate-batch (8 items) | 0.6 ms | 0.8 ms | 1.4 ms | 300 ms | PASS |
| POST /tts (cached mp3) | 1.1 ms | 1.4 ms | 19.5 ms | 300 ms | PASS |
| WebSocket frame round trip | 15.2 ms | 19.0 ms | 109.6 ms | 300 ms | PASS |

The websocket row is the camera→state loop every live frame takes (MediaPipe
keypoints + spotter + response JSON). Recognition quality measured earlier on
the same pipeline: 95.4% sign accuracy over 1185 clips, ~0.31 s from the end
of a sign to the word on screen, 20 fps through the web app.

## Display languages and speech

The button group in the top bar switches the interface between English,
Hindi, Tamil and Telugu; the choice is stored in `localStorage`. The finished
sentence is translated once (when **Finish sentence** is pressed) through
`POST /translate`; live gloss chips and the vocab list intentionally stay in
English so a signing session never fires background Groq requests. The learn
page translates its example-sentence table with a single
`POST /translate-batch` call per language (both endpoints cache results in
memory). Speech uses Edge neural voices through `POST /tts` (clips cached
under `cache/tts/`) and falls back to the browser voice if Edge is
unreachable.

## Repository layout and delivery

```
live/
  server.py          FastAPI app: pages, /ws recognition loop, /video, translation + TTS endpoints
  translation.py     Groq translation (sentence + batch) with caching
  tts.py             Edge TTS voices and mp3 cache
  groq_sentence.py   signs -> English sentence with rule checks and one retry
  sentence.py        offline rules engine (no network)
  live_demo.py       Recogniser + SignSpotter used by the server
  static/            app.html, learn.html, i18n.js (4-language dictionary), style.css
  tests/             pytest suite incl. integration flow and optional browser E2E
  perf_check.py      latency benchmark, writes perf_report.json
  start.ps1/.bat     one-command setup + launch
  requirements.txt   pinned dependencies for a clean machine
```

Architecture diagram (one page): see `ARCHITECTURE.md`.

Hackathon delivery: commit this folder’s changes as you go (at least one
commit per member before each Mentor Connect) and tag the final state:

```powershell
git add isl-translator/live
git commit -m "Phase 2: multilingual UI, Edge TTS, tests with coverage, perf evidence, one-command setup"
git tag phase2-final
git push origin main --tags
```

Assistive demo, not a medical device — verify translated meaning with the
signer.

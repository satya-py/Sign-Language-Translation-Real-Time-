# SignBridge AI — Phase-2 architecture (one page)

## Browser (static/, no build step)

```
app.html  ── camera frames (JPEG data URLs, ~20 fps) ──► WebSocket /ws
   │                                                       │ state JSON:
   │ i18n.js                                               │ mode, glosses,
   │  └ language switcher (EN/हिन्दी/தமிழ்/తెలుగు),        │ spelling, sentence,
   │    localStorage persistence, SB.t() dictionary         │ source, fps, spoke
   └ speak(): POST /tts  ──► <audio> playback               ▼
learn.html ── GET /gallery, /poster/{w}, /clip/{w}      FastAPI server.py
   └ language switch: one POST /translate-batch          │
     for the example-sentence table                       ├ /ws recognition loop
                                                          │   MediaPipe Holistic
External services                                        │   → SignSpotter (sign cut)
  Groq (REST, key in .env)                               │   → SignNet signs.pt
   ├ signs → English sentence (groq_sentence.py)         │   → glosses[]
   ├ /translate      one sentence → hi/ta/te            │   or action.h5 letters
   └ /translate-batch many texts  → hi/ta/te            │   → spelling[]
  Edge TTS (edge-tts)                                    ├ Finish sentence → Groq
   └ /tts {text, language} → cached mp3                  ├ /translate, /translate-batch
                                                          ├ /tts (tts.py, cache/tts/)
  POST /video (recorded clip fallback) ─────────────────► └ same recognition + sentence path
```

## Mermaid version

```mermaid
flowchart LR
  cam[Browser camera + frames] -- WebSocket /ws --> srv[FastAPI server.py]
  srv -- MediaPipe Holistic --> spot[SignSpotter]
  spot -- segment --> cls[SignNet signs.pt]
  spot -- letters mode --> fs[action.h5 fingerspelling]
  cls -- glosses --> wsx((state JSON to browser))
  srv -- finish sentence --> groq[Groq sentence builder]
  groq -- English sentence --> wsx
  srv -- POST /translate --> tr[translation.py Groq hi/ta/te]
  srv -- POST /translate-batch --> tr
  srv -- POST /tts --> tts[tts.py edge-tts voices]
  tts -- cached mp3 --> audio[browser audio playback]
  tr -- translated sentence --> wsx
  ui[i18n.js dictionary + language switcher] -- localStorage --> ui
  learn[learn.html] -- GET /gallery /poster /clip --> srv
  upl[POST /video upload] --> srv
```

## Data flow of one demo interaction

1. Frames stream over `/ws`; MediaPipe turns each into body-relative
   keypoints (`signfeat.py`), the spotter cuts a sign out when hands stop,
   SignNet labels it, and the label joins `glosses`.
2. **Finish sentence** posts the gloss list to Groq with strict order/name
   rules (`groq_sentence.py`); the English sentence returns over `/ws`.
3. If the header switcher is on Hindi/Tamil/Telugu, the page calls
   `POST /translate`; `translation.py` prompts Groq per language and caches.
4. **Speak aloud** (and the automatic read-back) call `POST /tts`;
   `tts.py` synthesizes with an Indian Edge voice on first use and serves the
   cached mp3 afterwards.
5. `/video` reuses the same recognition and sentence path for uploaded clips.

## Test and measurement hooks

- `pytest` (config in `pytest.ini`) covers the backend modules and asserts
  the frontend dictionary/pages contract offline; `test_integration_flow.py`
  walks the websocket session and the upload flow end to end.
- `perf_check.py` boots the real server and measures page, static, translate,
  batch, cached-TTS and websocket-frame latencies against the 300 ms budget,
  writing `perf_report.json`.
- `start.ps1` is the clean-machine entry point: venv, pinned requirements,
  model/.env checks, optional test gate, launch.

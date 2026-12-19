# SignBridge AI: action.h5 fingerspelling integration

## Files in this package
- `server.py`: replace `live/server.py`
- `fingerspell_runtime.py`: add to `live/fingerspell_runtime.py`
- `static/app.html`: replace `live/static/app.html`

Keep your existing:
- `live/groq_sentence.py`
- `live/sentence.py`
- `live/live_demo.py`
- `live/record.py`
- `live/models/signs.pt`
- `fingerspell/action.h5`
- `live/static/style.css`
- `live/static/learn.html`

## Expected project layout
isl-translator/
  fingerspell/
    action.h5
  live/
    server.py
    fingerspell_runtime.py
    groq_sentence.py
    sentence.py
    live_demo.py
    record.py
    models/signs.pt
    static/
      app.html
      style.css
      learn.html
    .env

The server expects `action.h5` at `../fingerspell/action.h5` relative to `live`.
If your actual file is elsewhere, start the server with `--letter-model "FULL_PATH_TO_action.h5"`.

## Install
Activate the existing `live/.venv` then run:
  python -m pip install tensorflow mediapipe opencv-python numpy python-dotenv fastapi "uvicorn[standard]" python-multipart

Do not reinstall PyTorch if it is already working.

## Groq
Keep your existing `live/.env`:
  GROQ_API_KEY=your_real_key
  GROQ_MODEL=openai/gpt-oss-20b

Never commit `.env`.

## Start
From the `live` directory:
  .\.venv\Scripts\Activate.ps1
  python server.py --host 127.0.0.1 --port 8000 --threshold 0.50 --letter-threshold 0.60

Open http://127.0.0.1:8000

## Interaction
1. Start camera.
2. Select Sign recognition to collect complete signs.
3. Select Fingerspelling to collect letters from action.h5.
4. Switching away from Fingerspelling closes the current spelled word.
5. Press Finish sentence to send all collected words once to Groq.
6. Clear resets the collected words and displayed sentence.

Fingerspelled alphabetic words are sent to Groq in braces, e.g. `{ANADIR}`.
Numeric sequences are sent without braces.

## Important
- This code assumes action.h5 has input shape `(None, 126)` and output shape `(None, 36)`.
- It assumes output order is digits 0-9, then A-Z, matching the supplied action_live.py.
- The letter pipeline mirrors the frame before MediaPipe Hands, matching action_live.py.
- Live sentence generation is manual only; there is no automatic pause-triggered Groq request.
- The uploaded-video endpoint uses the sign model only.

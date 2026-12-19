"""Edge TTS speech synthesis for the four display languages.

Microsoft Edge neural voices are used through edge-tts; every synthesized clip
is cached on disk keyed by voice + text, so a sentence spoken twice costs one
network call. Voice names can be overridden per language with the environment
variables EDGE_TTS_VOICE_ENGLISH / _HINDI / _TAMIL / _TELUGU.
"""

import asyncio
import hashlib
import os
from pathlib import Path

import edge_tts

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache" / "tts"

VOICES = {
    "english": "en-IN-NeerjaNeural",
    "hindi": "hi-IN-SwaraNeural",
    "tamil": "ta-IN-PallaviNeural",
    "telugu": "te-IN-ShrutiNeural",
}

# Alternatives if a male voice fits the demo better.
MALE_VOICES = {
    "english": "en-IN-PrabhatNeural",
    "hindi": "hi-IN-MadhurNeural",
    "tamil": "ta-IN-ValluvarNeural",
    "telugu": "te-IN-MohanNeural",
}


def voice_for(language):
    """Resolve the Edge voice for a display language."""
    language = str(language or "").lower().strip()
    if language not in VOICES:
        language = "english"

    override = os.getenv(f"EDGE_TTS_VOICE_{language.upper()}")
    if override:
        return override

    table = MALE_VOICES if os.getenv("EDGE_TTS_VOICE_GENDER", "").lower() == "male" else VOICES
    return table[language]


async def synthesize(text, language):
    """Return the path of an mp3 file speaking `text` in `language`.

    Raises RuntimeError with an actionable message when Edge TTS fails.
    """
    text = str(text or "").strip()
    if not text:
        raise ValueError("nothing to speak")

    voice = voice_for(language)
    key = hashlib.sha256(f"{voice}|{text}".encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{key}.mp3"

    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(str(tmp))
            tmp.replace(path)
        except Exception as error:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Edge TTS failed for voice '{voice}': {error}") from error

    return path

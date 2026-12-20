"""Offline tests for the Edge TTS layer (voice choice, caching, failures)."""

import pytest

import tts


def test_each_display_language_maps_to_its_own_voice():
    prefixes = {
        "english": "en-IN-",
        "hindi": "hi-IN-",
        "tamil": "ta-IN-",
        "telugu": "te-IN-",
    }
    for language, prefix in prefixes.items():
        assert tts.voice_for(language).startswith(prefix)
        assert tts.voice_for(language.upper()).startswith(prefix)


def test_unknown_language_falls_back_to_english():
    assert tts.voice_for("kannada") == tts.voice_for("english")
    assert tts.voice_for(None) == tts.voice_for("english")


def test_male_voice_selection_and_per_language_override(monkeypatch):
    monkeypatch.setenv("EDGE_TTS_VOICE_GENDER", "male")
    assert tts.voice_for("tamil") == "ta-IN-ValluvarNeural"
    assert tts.voice_for("hindi") == "hi-IN-MadhurNeural"

    monkeypatch.setenv("EDGE_TTS_VOICE_TELUGU", "te-IN-MohanNeural")
    assert tts.voice_for("telugu") == "te-IN-MohanNeural"


def test_synthesize_rejects_blank_text():
    with pytest.raises(ValueError):
        import asyncio
        asyncio.run(tts.synthesize("   ", "hindi"))


def test_synthesize_writes_once_and_reuses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path)
    saved = []

    class FakeCommunicate:
        def __init__(self, text, voice):
            saved.append((text, voice))

        async def save(self, path):
            with open(path, "wb") as handle:
                handle.write(b"ID3fake-audio")

    monkeypatch.setattr(tts.edge_tts, "Communicate", FakeCommunicate)

    import asyncio
    first = asyncio.run(tts.synthesize("नमस्ते", "hindi"))
    second = asyncio.run(tts.synthesize("नमस्ते", "hindi"))

    assert first == second
    assert first.exists()
    assert first.read_bytes() == b"ID3fake-audio"
    assert saved == [("नमस्ते", tts.voice_for("hindi"))]   # Edge hit exactly once
    assert not list(tmp_path.glob("*.part"))                # no temp files left behind


def test_synthesize_reports_edge_failure_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path)

    class BrokenCommunicate:
        def __init__(self, text, voice):
            pass

        async def save(self, path):
            raise OSError("network unreachable")

    monkeypatch.setattr(tts.edge_tts, "Communicate", BrokenCommunicate)

    import asyncio
    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(tts.synthesize("hello", "english"))
    assert "Edge TTS failed" in str(excinfo.value)
    assert "network unreachable" in str(excinfo.value)
    assert list(tmp_path.glob("*.mp3")) == []

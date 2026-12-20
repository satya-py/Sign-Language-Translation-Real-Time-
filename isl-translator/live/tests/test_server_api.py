"""API tests for the Phase-2 endpoints plus the sentence helper logic."""

import json

import pytest

import server
import translation


# --------------------------------------------------------------- static pages

def test_index_serves_the_translator_page(api):
    page = api.get("/")
    assert page.status_code == 200
    assert "SignBridge AI" in page.text
    assert "langSwitch" in page.text


def test_learn_page_serves_the_switcher_too(api):
    page = api.get("/learn")
    assert page.status_code == 200
    assert "langSwitch" in page.text
    assert "data-phrase" in page.text


def test_static_file_routing_and_404(api):
    ok = api.get("/static/i18n.js")
    assert ok.status_code == 200
    assert "sb:languagechange" in ok.text
    assert api.get("/static/style.css").status_code == 200
    missing = api.get("/static/does-not-exist.js")
    assert missing.status_code == 404


def test_poster_and_clip_routes(api):
    poster = api.get("/poster/fever")
    assert poster.status_code == 200
    assert poster.headers["content-type"].startswith("image/jpeg")
    assert api.get("/poster/no-such-sign").status_code == 404

    # gallery.json exists, so the clip lookup reaches the video-missing branch
    assert api.get("/clip/fever").status_code == 404


def test_gallery_lists_every_known_sign(api):
    body = api.get("/gallery").json()
    assert isinstance(body, list) and len(body) > 50
    assert {"word", "file", "seconds"} <= set(body[0])


# ---------------------------------------------------------------- /translate

def test_translate_english_returns_the_sentence(api):
    response = api.post("/translate", json={
        "sentence": "I have fever.", "language": "english"
    })
    assert response.status_code == 200
    assert response.json() == {
        "sentence": "I have fever.", "language": "english"
    }


def test_translate_into_every_indian_language(api, monkeypatch):
    monkeypatch.setattr(
        translation, "translate_sentence",
        lambda text, language: {"hindi": "एच", "tamil": "டி", "telugu": "టి"}[language]
    )
    for language in ("hindi", "tamil", "telugu"):
        response = api.post("/translate", json={
            "sentence": "I have fever.", "language": language
        })
        assert response.status_code == 200
        body = response.json()
        assert body["language"] == language
        assert body["sentence"]


def test_translate_rejects_empty_sentence_and_unknown_language(api):
    assert api.post("/translate", json={"sentence": "  ", "language": "hindi"}).status_code == 400
    assert api.post("/translate", json={
        "sentence": "I have fever.", "language": "kannada"
    }).status_code == 400


def test_translate_reports_backend_failures_as_502(api, monkeypatch):
    def explode(text, language):
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    monkeypatch.setattr(translation, "translate_sentence", explode)
    response = api.post("/translate", json={
        "sentence": "I have fever.", "language": "hindi"
    })
    assert response.status_code == 502


# ---------------------------------------------------------- /translate-batch

def test_translate_batch_passthrough_for_english(api):
    body = api.post("/translate-batch", json={
        "items": ["thank you", "fever"], "language": "english"
    }).json()
    assert body == {"language": "english", "translations": ["thank you", "fever"]}


def test_translate_batch_for_indian_languages(api, monkeypatch):
    seen = {}

    def fake_batch(texts, language):
        seen["args"] = (list(texts), language)
        return ["एच", "बी"]

    monkeypatch.setattr(translation, "translate_batch", fake_batch)
    body = api.post("/translate-batch", json={
        "items": ["thank you", "fever"], "language": "hindi"
    }).json()
    assert body["translations"] == ["एच", "बी"]
    assert seen["args"] == (["thank you", "fever"], "hindi")


def test_translate_batch_validates_input(api):
    base = "/translate-batch"
    assert api.post(base, json={"items": ["x"], "language": "kannada"}).status_code == 400
    assert api.post(base, json={"items": [], "language": "hindi"}).status_code == 400
    assert api.post(base, json={"language": "hindi"}).status_code == 400
    too_many = api.post(base, json={
        "items": ["w"] * (server.BATCH_ITEM_LIMIT + 1), "language": "hindi"
    })
    assert too_many.status_code == 400


# ----------------------------------------------------------------------- /tts

def test_tts_returns_cached_mp3(api, monkeypatch, tmp_mp3):
    requested = []

    async def fake_synthesize(text, language):
        requested.append((text, language))
        return tmp_mp3

    monkeypatch.setattr(server.tts, "synthesize", fake_synthesize)
    response = api.post("/tts", json={"text": "मुझे बुखार है।", "language": "hindi"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content.startswith(b"ID3")
    assert requested == [("मुझे बुखार है।", "hindi")]


def test_tts_validates_text_and_language(api, monkeypatch, tmp_mp3):
    assert api.post("/tts", json={"text": "   ", "language": "hindi"}).status_code == 400

    async def fake_synthesize(text, language):
        return tmp_mp3

    monkeypatch.setattr(server.tts, "synthesize", fake_synthesize)
    # An unsupported language falls back to English instead of failing.
    response = api.post("/tts", json={"text": "hello", "language": "kannada"})
    assert response.status_code == 200


def test_tts_surfaces_synthesis_errors_as_502(api, monkeypatch):
    async def explode(text, language):
        raise RuntimeError("Edge TTS failed for voice 'hi-IN-SwaraNeural': offline")

    monkeypatch.setattr(server.tts, "synthesize", explode)
    assert api.post("/tts", json={"text": "hello", "language": "hindi"}).status_code == 502


# ---------------------------------------------- sentence helpers in server.py

def test_make_sentence_uses_offline_rules_without_groq(monkeypatch):
    monkeypatch.setitem(server.STATE, "use_groq", False)
    text, source = server.make_sentence(["i", "sick", "today"])
    assert (text, source) == ("I am sick today.", "rules")


def test_make_sentence_returns_none_for_empty_or_idle_input():
    assert server.make_sentence([]) == ("", "none")
    assert server.make_sentence(["idle", "idle"]) == ("", "none")


def test_make_sentence_attaches_fingerspelled_names(monkeypatch):
    monkeypatch.setitem(server.STATE, "use_groq", False)
    text, source = server.make_sentence(["friend", "{ANADIR}", "sick"])
    assert source == "rules"
    assert "Anadir" in text
    assert "friend" in text.lower()


def test_close_spelling_word_formats_names_and_numbers():
    glosses = []
    server.close_spelling_word(["A", "N", "A"], glosses)
    server.close_spelling_word(["1", "2"], glosses)
    assert glosses == ["{ANA}", "12"]


def test_close_spelling_word_ignores_empty_spelling():
    glosses = ["hello"]
    server.close_spelling_word([], glosses)
    assert glosses == ["hello"]

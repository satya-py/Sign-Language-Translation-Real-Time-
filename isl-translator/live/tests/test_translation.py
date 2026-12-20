"""Offline tests for the English -> Hindi/Tamil/Telugu translation layer."""

import pytest

import translation


def test_english_sentence_is_returned_unchanged():
    assert translation.translate_sentence("I have fever.", "english") == "I have fever."


def test_blank_sentence_returns_empty():
    assert translation.translate_sentence("   ", "english") == ""


@pytest.mark.parametrize("language", ["kannada", "", "HINDI-ish", None])
def test_unsupported_language_is_rejected(language):
    with pytest.raises(ValueError):
        translation.translate_sentence("I have fever.", language)


def test_groq_sentence_translation_and_cache(monkeypatch):
    calls = []

    def fake_call(system_prompt, user_content, max_tokens):
        calls.append(user_content)
        assert "Hindi" in system_prompt
        assert "native Hindi script" in system_prompt
        assert user_content == "I have fever."
        return "मुझे बुखार है।"

    monkeypatch.setattr(translation, "_call_groq", fake_call)
    monkeypatch.setitem(translation._CACHE, "hindi", {})

    assert translation.translate_sentence("I have fever.", "hindi") == "मुझे बुखार है।"
    # The cached copy is served without a second Groq call.
    assert translation.translate_sentence("I have fever.", "hindi") == "मुझे बुखार है।"
    assert len(calls) == 1


def test_batch_english_is_passthrough():
    items = ["thank you", "fever", "I have fever."]
    assert translation.translate_batch(items, "english") == items


def test_batch_uses_cache_for_repeated_words(monkeypatch):
    monkeypatch.setitem(translation._CACHE, "tamil", {"fever": "காய்ச்சல்"})
    monkeypatch.setattr(
        translation, "_call_groq",
        lambda *args: (_ for _ in ()).throw(RuntimeError("offline test"))
    )
    out = translation.translate_batch(["fever", "fever", "cough"], "tamil")
    assert out[0] == "காய்ச்சல்"
    assert out[1] == "காய்ச்சல்"          # second occurrence served from cache
    assert out[2] == "cough"                # unreachable Groq keeps English


def test_batch_translates_missing_items_once(monkeypatch):
    monkeypatch.setitem(translation._CACHE, "telugu", {})
    requests = []

    def fake_call(system_prompt, user_content, max_tokens):
        requests.append(user_content)
        assert "Telugu" in system_prompt
        assert '"items"' in system_prompt
        return '{"translations": ["ధన్యవాదాలు", "జ్వరం"]}'

    monkeypatch.setattr(translation, "_call_groq", fake_call)
    out = translation.translate_batch(["thank you", "fever", "thank you"], "telugu")
    assert out == ["ధన్యవాదాలు", "జ్వరం", "ధన్యవాదాలు"]
    assert len(requests) == 1              # duplicates collapse into one Groq call
    assert translation._CACHE["telugu"]["thank you"] == "ధన్యవాదాలు"


def test_batch_failed_call_keeps_english_without_fan_out(monkeypatch, capsys):
    """A bad batch answer must degrade to English, not N extra Groq calls."""
    monkeypatch.setitem(translation._CACHE, "hindi", {})
    calls = []

    def fake_call(system_prompt, user_content, max_tokens):
        calls.append(user_content)
        return '{"translations": ["only-one"]}'   # wrong length for 2 items

    monkeypatch.setattr(translation, "_call_groq", fake_call)
    out = translation.translate_batch(["fever", "cough"], "hindi")
    assert out == ["fever", "cough"]              # source text survives intact
    assert len(calls) == 1                         # no per-item fan-out
    assert "keeping source text" in capsys.readouterr().out
    assert translation._CACHE["hindi"] == {}      # nothing bad was cached


def test_batch_without_api_key_keeps_english(monkeypatch):
    monkeypatch.setitem(translation._CACHE, "tamil", {})
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        translation, "_call_groq",
        lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("GROQ_API_KEY is missing from .env"))
    )
    out = translation.translate_batch(["thank you", "fever"], "tamil")
    assert out == ["thank you", "fever"]


def test_parse_translation_list_accepts_fenced_and_chatty_answers():
    fenced = '```json\n{"translations": ["अ", "ब"]}\n```'
    chatty = 'Sure! Here you go: {"translations":["a","b","c"]}'
    assert translation._parse_translation_list(fenced, 2) == ["अ", "ब"]
    assert translation._parse_translation_list(chatty, 3) == ["a", "b", "c"]


@pytest.mark.parametrize("bad,expected", [
    ("no json here", 2),
    ('{"translations":["only-one"]}', 2),
    ('{"translations":[]}', 1),
    ('{"wrong":[]}', 2),
])
def test_parse_translation_list_rejects_bad_answers(bad, expected):
    with pytest.raises(ValueError):
        translation._parse_translation_list(bad, expected)


def test_unsupported_batch_language_is_rejected():
    with pytest.raises(ValueError):
        translation.translate_batch(["fever"], "french")

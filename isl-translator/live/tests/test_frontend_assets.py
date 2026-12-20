"""Frontend asset checks: the i18n dictionary and the pages must stay in sync.

Runs without a browser or Node: the JavaScript dictionary is parsed with the
same kind of regular expressions a bundler lint would use, and every key the
pages reference must exist with all four languages.
"""

import re
from pathlib import Path

LIVE_DIR = Path(__file__).resolve().parents[1]
STATIC = LIVE_DIR / "static"
LANGUAGES = ("english", "hindi", "tamil", "telugu")


def i18n_source():
    return (STATIC / "i18n.js").read_text(encoding="utf-8")


def dictionary_keys():
    return set(re.findall(r'^\s{4}"([a-zA-Z0-9_.]+)":\s*\{', i18n_source(), re.M))


def page_text(name):
    return (STATIC / name).read_text(encoding="utf-8")


def referenced_keys(name):
    text = page_text(name)
    keys = set()
    for attr in ("data-i18n", "data-i18n-placeholder", "data-i18n-aria"):
        keys |= set(re.findall(attr + r'="([^"]+)"', text))
    # SB.t("key") and SB.t(cond ? "a" : "b") literals:
    keys |= set(re.findall(r'SB\.t\(\s*["\']([^"\']+)["\']', text))
    keys |= set(re.findall(r'SB\.t\([^)]*?["\']([a-z]+\.[a-zA-Z0-9_.]+)["\']', text))
    keep = re.compile(r"[a-z][a-z0-9_]*(\.[A-Za-z0-9_]+)+")
    return {key for key in keys if keep.fullmatch(key)}


def test_every_dictionary_key_defines_all_four_languages():
    source = i18n_source()
    blocks = re.split(r'\n\s{4}"', "\n" + source.split("STRINGS = {", 1)[1])
    entries = re.findall(
        r'"([a-zA-Z0-9_.]+)":\s*\{(.*?)\n\s{4}\},', source, re.S
    )
    assert entries, "dictionary could not be parsed"
    for key, body in entries:
        for language in LANGUAGES:
            assert re.search(language + r':\s*"', body), (key, language)


def test_pages_reference_only_existing_dictionary_keys():
    keys = dictionary_keys()
    for page in ("app.html", "learn.html"):
        missing = referenced_keys(page) - keys
        assert not missing, (page, sorted(missing))


def test_static_status_messages_use_the_dictionary_not_literals():
    app = page_text("app.html")
    assert '"connection error"' not in app
    assert '"server disconnected"' not in app


def test_language_switcher_is_present_with_all_four_languages():
    for page in ("app.html", "learn.html"):
        text = page_text(page)
        assert 'id="langSwitch"' in text
        for code in LANGUAGES:
            assert f'data-lang="{code}"' in text
        assert "sb:languagechange" in text or page == "learn.html"
        assert "SB.init()" in text


def test_sentence_placeholder_is_translatable():
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "var(--sentence-placeholder" in css
    assert "sentence.placeholder" in i18n_source()


def test_tts_is_wired_into_the_translator_page():
    app = page_text("app.html")
    assert '"/tts"' in app
    assert "speakWithBrowser" in app          # graceful fallback stays in place
    assert "stopSpeaking" in app


def test_learn_page_batches_phrase_translation_and_keeps_tiles_english():
    # Live gloss chips and the vocab list intentionally stay in English so a
    # signing session never fires background Groq requests; the finished
    # sentence is translated once, when Finish Sentence is pressed.
    app = page_text("app.html")
    assert '"/translate"' in app
    assert '"/tts"' in app
    assert "Live glosses are intentionally kept in English." in app
    assert "Vocabulary is shown in English" in app
    assert "vocabByLanguage" in app            # structure kept for future use

    learn = page_text("learn.html")
    assert "/translate-batch" in learn          # one batch call for the phrase table
    assert "phraseTranslations" in learn         # phrases translate per language
    assert "renderTiles('english')" in learn     # tile labels always stay English
    assert "PHRASES" in learn

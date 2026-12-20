
import json
import os
import re
import urllib.request
import urllib.error

from dotenv import load_dotenv

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

LANGUAGES = {
    "english": "English",
    "hindi": "Hindi",
    "tamil": "Tamil",
    "telugu": "Telugu",
}

# language -> {english source text: translated text}
_CACHE = {code: {} for code in LANGUAGES}


def _api_key():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")
    return api_key


def _call_groq(system_prompt, user_content, max_tokens):
    """One Groq chat call. Returns the message text or raises RuntimeError."""
    payload = {
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.1,
        "max_completion_tokens": max_tokens
    }

    request = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "User-Agent": "SignBridgeAI/1.0"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
        translated = result["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq API error {error.code}: {details}")
    except urllib.error.URLError as error:
        raise RuntimeError(f"Network error: {error.reason}")
    except (KeyError, IndexError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid Groq response: {error}")

    if not translated:
        raise RuntimeError("Groq returned an empty translation")
    return translated


def _normalise_language(target_language):
    language = str(target_language or "").lower().strip()
    if language not in LANGUAGES:
        raise ValueError("Unsupported language")
    return language


def translate_sentence(english_sentence, target_language):
    """Translate one completed English sentence into the target language."""
    english_sentence = str(english_sentence or "").strip()
    if not english_sentence:
        return ""

    language = _normalise_language(target_language)
    if language == "english":
        return english_sentence

    cached = _CACHE[language].get(english_sentence)
    if cached is not None:
        return cached

    language_name = LANGUAGES[language]
    system_prompt = f"""
You are a professional English to {language_name} translator.

Translate the supplied English sentence into natural,
grammatically correct {language_name}.

Rules:
1. Preserve the original meaning.
2. Do not add or remove information.
3. Keep personal names unchanged.
4. Do not explain the translation.
5. Return only the translated sentence.
6. Use the native {language_name} script.
"""
    translated = _call_groq(system_prompt, english_sentence, 300)
    _CACHE[language][english_sentence] = translated
    return translated


def _parse_translation_list(raw, expected):
    """Pull a JSON list of translated strings out of a model answer."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("answer is not a JSON object")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"answer is not valid JSON: {error}")

    values = None
    if isinstance(data, dict):
        for key in ("translations", "items", "results"):
            candidate = data.get(key)
            if isinstance(candidate, list):
                values = candidate
                break
    elif isinstance(data, list):
        values = data

    if not values or len(values) != expected:
        raise ValueError(
            f"expected {expected} translations, parsed {len(values) if values else 0}"
        )

    return [str(value).strip() for value in values]


def translate_batch(items, target_language):
    """Translate several English texts in one call; cached per language.

    items: list of English strings (words, phrases or full sentences).
    Returns a list of translations in the same order.
    """
    texts = [str(item or "").strip() for item in items]
    language = _normalise_language(target_language)
    if language == "english":
        return texts

    results = [None] * len(texts)
    pending = {}          # english text -> index (first occurrence)
    for index, text in enumerate(texts):
        if not text:
            results[index] = ""
            continue
        cached = _CACHE[language].get(text)
        if cached is not None:
            results[index] = cached
        elif text not in pending:
            pending[text] = index

    if not pending:
        return results

    missing = list(pending.keys())
    language_name = LANGUAGES[language]
    system_prompt = f"""
You are a professional English to {language_name} translator.

The user message is a JSON object: {{"items": [...]}}.
Translate every item into natural {language_name}, one translated
string per input item, in the same order.

Rules:
1. Translate each item independently and keep its meaning.
2. Keep personal names, digits and single letters unchanged.
3. Use the native {language_name} script for everything else.
4. Do not merge, split, drop or add items.
5. Return ONLY a JSON object of the form
   {{"translations": ["...", "..."]}} with exactly one translation
   per input item and nothing else.
"""
    user_content = json.dumps({"items": missing}, ensure_ascii=False)

    try:
        raw = _call_groq(
            system_prompt,
            user_content,
            300 + 60 * len(missing)
        )
        values = _parse_translation_list(raw, len(missing))
    except (RuntimeError, ValueError) as error:
        # Do not fan one failed batch request out into N individual Groq calls.
        # Return the English source text for failed items; the UI remains usable
        # and the next explicit user action can retry if appropriate.
        print(f"[BATCH TRANSLATION FALLBACK] {error}; keeping source text", flush=True)
        for text in missing:
            results[pending[text]] = text
        return results

    for text, value in zip(missing, values):
        if value:
            _CACHE[language][text] = value
        results[pending[text]] = value or text

    # Backfill duplicates and any slot the fallback loop could not fill.
    for index, text in enumerate(texts):
        if results[index] is None and text:
            results[index] = _CACHE[language].get(text) or text

    return results

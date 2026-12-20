"""groq_sentence.py - recognised signs + fingerspelled names -> English, using Groq.

combined.py calls this when you press C. It never fails silently: if Groq cannot answer, it
raises GroqError with the real reason, and combined.py prints it before using the offline rules.

Test your key, model and prompt in a few seconds, without the camera:

    PowerShell:   $env:GROQ_API_KEY="your_key"
                  python groq_sentence.py

Pick a different model (default below) with:   $env:GROQ_MODEL="llama-3.3-70b-versatile"
    openai/gpt-oss-120b        strict instruction following (default), a bit slower
    llama-3.3-70b-versatile    faster, a little less strict
"""

import json
import os
import re
import urllib.error
import urllib.request
from dotenv import load_dotenv

load_dotenv()

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"

# Pronouns are not checked for order: "I" becomes "my" in "My name is ...", "we" becomes "our".
SKIP_IN_ORDER_CHECK = {"i", "he", "she", "we", "they", "you"}


class GroqError(RuntimeError):
    """Raised with a message a human can act on."""



SYSTEM = """\
You convert Indian Sign Language glosses into English. This is a strict,
mechanical task: follow every rule exactly.

INPUT: The signs a person made, in the order they signed them,
separated by " | ".

OUTPUT: One or two short English sentences and NOTHING else.
No quotes, notes, explanations or reasoning.

RULES

1. KEEP THE ORDER.
Mention the signs in exactly the order given.
Never reorder, merge, drop, or move a sign earlier or later.
You MAY insert small grammar words between or around the signs
(pronouns, am/is/are/have/has, a/the/to/of/in/at, and, my)
and change a verb's form (COME -> coming), but the signs themselves
must stay in the same sequence.

2. USE EVERY SIGN AND ADD NOTHING ELSE.
Do not invent new symptoms, people, places, times, numbers or names.
Use only the information provided by the signs.
Add only the minimum English grammar needed.

3. PRONOUNS AND NAMES.
"I" is the pronoun for the person signing.
A word is a name ONLY if it is inside {curly braces}.
A word without braces is NEVER a name.
Never write "name" unless a braced word is present.
Do not assume that every braced name belongs to the signer.

4. FINGERSPELLED NAMES AND THEIR CONTEXT.
A {BRACED} word was fingerspelled letter by letter, and it is a name.
Copy its spelling exactly and capitalise only the first letter.
Never translate, correct, or invent a different spelling.

Interpret the name using these rules:

- If MY or I followed by NAME appears before the braced word,
  interpret it as the signer's own name.
  Example: MY | NAME | {ANADIR}
  -> My name is Anadir.

- If FRIEND, MOTHER, FATHER, DOCTOR or another person word
  comes directly before the braced word, associate the name
  with that person.
  Example: FRIEND | {ANADIR} | SICK
  -> My friend Anadir is sick.

- If a braced name appears at the beginning of a command
  or before an action directed towards that person, treat it
  as the person being addressed when the context supports it.
  Example: {ANADIR} | COME | TOMORROW
  -> Anadir, come tomorrow.

- A standalone braced name does NOT automatically mean
  "My name is ...".
  Do not assume the signer owns the name.

- If the context does not identify the person's relationship,
  preserve the name neutrally. Never invent a relationship.

5. TENSE.
YESTERDAY -> past tense.
TOMORROW -> future tense.
Otherwise -> present tense.
Preserve the time signs in their original order.

6. HOSPITAL MEANINGS.
HOT = fever.
COLD = chills.
BAD = not feeling well.
BATHROOM = needs the toilet.
Use these meanings only in the appropriate context.

7. NATURAL ENGLISH.
Produce grammatically correct, short and understandable English.
Do not add unnecessary explanations or extra information.
Preserve the intended meaning and signing order.

EXAMPLES

SIGNS: I | HEADACHE | TODAY | COME | FAMILY
ANSWER: I have a headache today. Come, family.

SIGNS: I | SICK | TODAY
ANSWER: I am sick today.

SIGNS: I | HOT | NIGHT
ANSWER: I have a fever at night.

SIGNS: MOTHER | HOSPITAL | YESTERDAY
ANSWER: My mother was at the hospital yesterday.

SIGNS: DOCTOR | MEDICINE | MORNING
ANSWER: The doctor gives medicine in the morning.

SIGNS: I | {ANADIR}
ANSWER: I am Anadir.

SIGNS: MY | NAME | {ANADIR}
ANSWER: My name is Anadir.

SIGNS: {ANADIR} | COME | TOMORROW
ANSWER: Anadir, come tomorrow.

SIGNS: {ANADIR} | GO | HOSPITAL
ANSWER: Anadir, go to the hospital.

SIGNS: I | HEADACHE | TODAY | {ANADIR}
ANSWER: I have a headache today. Anadir.

SIGNS: I | {SHINJAN} | HEADACHE
ANSWER: I am Shinjan. I have a headache.

SIGNS: FRIEND | {ANADIR} | SICK
ANSWER: My friend Anadir is sick.

SIGNS: {ANADIR} | COME | TOMORROW
ANSWER: Anadir, come tomorrow.

SIGNS: COME | {ANADIR} | TOMORROW
ANSWER: Come, Anadir, tomorrow.

SIGNS: HELLO | HOW_ARE_YOU
ANSWER: Hello, how are you?

SIGNS: THANK_YOU
ANSWER: Thank you.

FINAL REQUIREMENT:
Return only the translated English sentence.
Never return explanations, notes, alternative translations,
or information that was not supplied by the signs.
"""


def _is_name(word):
    return word.startswith("{") and word.endswith("}") and len(word) > 2


def _ask(messages, model, key, timeout):
    """One call to Groq. Returns the answer text or raises GroqError."""
    payload = {"model": model, "temperature": 0.1, "messages": messages}
    if "gpt-oss" in model:
        # Reasoning models spend tokens thinking before they answer, so the limit must leave
        # room for that. "low" keeps it quick; this task does not need long reasoning.
        payload["reasoning_effort"] = "low"
        payload["max_completion_tokens"] = 900
    else:
        payload["max_completion_tokens"] = 150
    request = urllib.request.Request(
        URL, data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            # Groq sits behind Cloudflare, which can reject Python's default user agent
            # with a 403, so we always send our own.
            "User-Agent": "SignAI/1.0",
        })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise GroqError(f"Groq answered HTTP {error.code} for model '{model}': {detail}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise GroqError(f"could not reach Groq: {error}") from error
    except ValueError as error:
        raise GroqError(f"Groq sent something that is not JSON: {error}") from error
    try:
        text = body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as error:
        raise GroqError(f"unexpected Groq reply: {str(body)[:300]}") from error
    text = text.strip()
    text = re.sub(r"^\s*ANSWER:\s*", "", text, flags=re.I).strip().strip('"').strip()
    if not text:
        raise GroqError("Groq returned an empty answer (if the model is gpt-oss, "
                        "the token limit may have been used up by its reasoning)")
    return text


def check(words, text):
    """Returns None if the answer follows the rules, else (kind, message).

    kind "hard": a rule that must never be broken (lost or invented name).
    kind "soft": the signs are out of order. Worth one retry, then we accept it with a warning.
    """
    low = text.lower()
    names = [w[1:-1] for w in words if _is_name(w)]
    for name in names:
        if name.lower() not in low:
            return "hard", f"the spelled name '{name}' is missing from the answer"
    if not names and re.search(r"\bname\b", low):
        return "hard", ("the answer talks about a name, but no sign was fingerspelled; "
                        "'I' is the pronoun, not a name")
    last = -1
    for word in words:
        base = word[1:-1].lower() if _is_name(word) else word.lower().split("_")[0]
        if base in SKIP_IN_ORDER_CHECK or base.isdigit() or len(base) < 3:
            continue
        stem = base if _is_name(word) else base[:3]
        match = re.search(r"\b" + re.escape(stem), low)
        if not match:
            continue                              # e.g. HOT -> "fever": different word, skip
        if match.start() < last:
            return "soft", f"'{word}' appears out of order"
        last = match.start()
    return None


def sentence_from_words(words, timeout=12):
    """words: ['i', 'headache', '{ANADIR}', 'today'] -> 'I have a headache. My name is Anadir. ...'"""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError('GROQ_API_KEY is not set in THIS terminal. In PowerShell run: '
                        '$env:GROQ_API_KEY="your_key"  and start combined.py from the same window.')
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
    signs = " | ".join(str(w).upper() for w in words)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"SIGNS: {signs}"}]
    print(f"  groq model: {model}", flush=True)

    text = _ask(messages, model, key, timeout)
    problem = check(words, text)
    if problem is None:
        return text

    # One retry, telling the model exactly which rule it broke.
    print(f"  first answer rejected ({problem[1]}): {text!r} -> asking again", flush=True)
    messages += [{"role": "assistant", "content": text},
                 {"role": "user", "content":
                  f"That answer broke a rule: {problem[1]}. Rewrite it following ALL the rules. "
                  f"Keep the signs in this exact order: {signs}"}]
    text = _ask(messages, model, key, timeout)
    problem = check(words, text)
    if problem is None:
        return text
    if problem[0] == "hard":
        raise GroqError(f"answer rejected twice ({problem[1]}): {text!r}")
    print(f"  WARNING: {problem[1]}; using the answer anyway: {text!r}", flush=True)
    return text


def sentence_and_translation_from_words(words, target_language, timeout=20):
    """Build English and the requested translation in one Groq request."""
    languages = {
        "english": "English",
        "hindi": "Hindi",
        "tamil": "Tamil",
        "telugu": "Telugu",
    }
    language = str(target_language or "english").lower().strip()
    if language not in languages:
        raise GroqError(f"unsupported target language: {language}")

    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError("GROQ_API_KEY is not set")

    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
    signs = " | ".join(str(w).upper() for w in words)
    target = languages[language]
    system = SYSTEM + f"""

ADDITIONAL OUTPUT FORMAT:
Convert the signs into English using ALL rules above. Then translate that
English sentence into natural {target}. Keep personal names, digits and
meaning unchanged. Use native {target} script when applicable.

Return ONLY a valid JSON object with exactly these two string fields:
{{"english": "English sentence", "translated": "Translated sentence"}}
Do not include markdown fences or any text outside the JSON.
"""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"SIGNS: {signs}"},
    ]
    print(f"  groq model: {model} (sentence + {target})", flush=True)
    raw = _ask(messages, model, key, timeout)

    try:
        data = json.loads(raw)
        english = str(data.get("english", "")).strip()
        translated = str(data.get("translated", "")).strip()
    except (json.JSONDecodeError, AttributeError, TypeError) as error:
        raise GroqError(f"Groq returned invalid sentence/translation JSON: {error}") from error

    if not english or not translated:
        raise GroqError("Groq returned an empty English sentence or translation")

    problem = check(words, english)
    if problem and problem[0] == "hard":
        raise GroqError(f"English sentence failed validation: {problem[1]}")

    return {"english": english, "translated": translated, "language": language}


if __name__ == "__main__":
    tests = [["i", "headache", "today", "come", "family"],
             ["i", "headache", "{ANADIR}", "today"],
             ["i", "{SHINJAN}"],
             ["friend", "{ANADIR}", "sick"], ["{ANADIR}", "come", "tomorrow"], ["my", "name", "{ANADIR}"],]
    for words in tests:
        try:
            print(words, "->", sentence_from_words(words))
        except GroqError as error:
            print(words, "-> FAILED:", error)
            break

import os
import json
import urllib.request
import urllib.error

from dotenv import load_dotenv

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def translate_sentence(english_sentence, target_language):
    """
    Translate a completed English sentence into Hindi or Telugu.
    English is returned unchanged.
    """

    if not english_sentence or not english_sentence.strip():
        return ""

    languages = {
        "english": "English",
        "hindi": "Hindi",
        "telugu": "Telugu"
    }

    target_language = target_language.lower().strip()

    if target_language not in languages:
        raise ValueError("Unsupported language")

    language = languages[target_language]

    if target_language == "english":
        return english_sentence

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    system_prompt = f"""
You are a professional English to {language} translator.

Translate the supplied English sentence into natural,
grammatically correct {language}.

Rules:
1. Preserve the original meaning.
2. Do not add or remove information.
3. Keep personal names unchanged.
4. Do not explain the translation.
5. Return only the translated sentence.
6. Use the native {language} script.
"""

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": english_sentence
            }
        ],
        "temperature": 0.1,
        "max_completion_tokens": 300
    }

    request = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SignBridgeAI/1.0"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))

        translated = result["choices"][0]["message"]["content"].strip()

        if not translated:
            raise RuntimeError("Groq returned an empty translation")

        return translated

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq API error {error.code}: {details}")

    except urllib.error.URLError as error:
        raise RuntimeError(f"Network error: {error.reason}")

    except (KeyError, IndexError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid Groq response: {error}")

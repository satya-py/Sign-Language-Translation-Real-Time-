"""Offline tests for the Groq sentence builder: name rules, order checks, retries."""

import json
import urllib.error

import pytest

import groq_sentence as G


def test_braced_words_are_recognised_as_names():
    assert G._is_name("{ANADIR}")
    assert not G._is_name("ANADIR")
    assert not G._is_name("{}")


def test_check_accepts_a_correct_answer():
    problem = G.check(["my", "name", "{ANADIR}"], "My name is Anadir.")
    assert problem is None


def test_check_flags_a_missing_name_as_hard():
    kind, _ = G.check(["friend", "{ANADIR}", "sick"], "My friend is sick.")
    assert kind == "hard"


def test_check_flags_unprompted_name_mention_as_hard():
    kind, _ = G.check(["i", "sick"], "My name is Anadir and I am sick.")
    assert kind == "hard"


def test_check_flags_reordered_signs_as_soft():
    kind, _ = G.check(["i", "sick", "today"], "Today I am sick.")
    assert kind == "soft"


def test_check_ignores_pronoun_order_and_synonym_swaps():
    # HOT -> "fever" never matches the stem, and pronouns are exempt from order.
    assert G.check(["i", "hot", "night"], "I have a fever at night.") is None
    assert G.check(["he", "come"], "He is coming.") is None


def _urllib_error(status=429, body=b'{"error":"quota"}'):
    fake_response = type("R", (), {"read": lambda self: body, "close": lambda self: None})()
    return urllib.error.HTTPError("https://api.groq.com", status, "boom", None, fake_response)


def test_ask_reports_http_and_network_failures(monkeypatch):
    def raise_http(request, timeout):
        raise _urllib_error()

    monkeypatch.setattr(G.urllib.request, "urlopen", raise_http)
    with pytest.raises(G.GroqError) as excinfo:
        G._ask([], "model", "key", 5)
    assert "HTTP 429" in str(excinfo.value)

    def raise_url(request, timeout):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(G.urllib.request, "urlopen", raise_url)
    with pytest.raises(G.GroqError) as excinfo:
        G._ask([], "model", "key", 5)
    assert "could not reach Groq" in str(excinfo.value)


def test_ask_rejects_empty_and_non_json_replies(monkeypatch):
    def reply(payload):
        class Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return payload

        return Ctx()

    monkeypatch.setattr(G.urllib.request, "urlopen", lambda req, timeout: reply(b"not json"))
    with pytest.raises(G.GroqError) as bad_json:
        G._ask([], "model", "key", 5)
    assert "not JSON" in str(bad_json.value)

    monkeypatch.setattr(
        G.urllib.request, "urlopen",
        lambda req, timeout: reply(json.dumps({"choices": [{"message": {"content": ""}}]}).encode())
    )
    with pytest.raises(G.GroqError) as empty:
        G._ask([], "model", "key", 5)
    assert "empty answer" in str(empty.value)


def test_sentence_from_words_requires_an_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(G.GroqError) as excinfo:
        G.sentence_from_words(["i", "sick"])
    assert "GROQ_API_KEY" in str(excinfo.value)


def test_sentence_from_words_retries_once_then_accepts(monkeypatch, capsys):
    answers = [
        "Reordered junk today sick",     # rejected: order violation
        "I am sick today.",               # retry accepted
    ]
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(G, "_ask", lambda messages, model, key, timeout: answers.pop(0))
    assert G.sentence_from_words(["i", "sick", "today"]) == "I am sick today."
    assert "asking again" in capsys.readouterr().out


def test_sentence_from_words_fails_after_two_hard_violations(monkeypatch, capsys):
    answers = ["The signer skipped the name.", "My friend is fine."]  # neither names ANADIR
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(G, "_ask", lambda messages, model, key, timeout: answers.pop(0))
    with pytest.raises(G.GroqError) as excinfo:
        G.sentence_from_words(["friend", "{ANADIR}", "sick"])
    assert "rejected twice" in str(excinfo.value)


def test_sentence_from_words_accepts_a_soft_violation_with_warning(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        G, "_ask",
        lambda messages, model, key, timeout: "Today I am sick."
    )
    assert G.sentence_from_words(["i", "sick", "today"]) == "Today I am sick."
    assert "WARNING" in capsys.readouterr().out

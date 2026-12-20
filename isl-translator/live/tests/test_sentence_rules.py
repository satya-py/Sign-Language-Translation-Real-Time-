"""Offline rules-engine tests: every sign sequence becomes correct English."""

import sentence as S

# (glosses, expected sentence). None = only assert that no sign is dropped.
CASES = [
    (["hello"], "Hello!"),
    (["hello", "how_are_you"], "Hello! How are you?"),
    (["thank_you"], "Thank you."),
    (["cough"], "I have a cough."),
    (["tired"], "I feel tired."),
    (["hot"], "I have a fever."),
    (["trouble_breathing"], "I have trouble breathing."),
    (["headache", "cough"], "I have a headache and a cough."),
    (["fever", "cough", "tired"], "I have a fever and a cough and feel tired."),
    (["nausea", "tired"], "I feel nauseous and tired."),
    (["i", "sick", "today"], "I am sick today."),
    (["sick", "yesterday"], "I was sick yesterday."),
    (["i", "hot", "night"], "I have a fever at night."),
    (["mother", "fever", "yesterday"], "My mother had a fever yesterday."),
    (["you", "healthy"], "You are healthy."),
    (["he", "dead"], "He is dead."),
    (["young", "strong"], "I am young and strong."),
    (["i", "hospital"], "I am going to the hospital."),
    (["i", "hospital", "yesterday"], "I was at the hospital yesterday."),
    (["i", "bed"], "I am in bed."),
    (["i", "medicine"], "I need medicine."),
    (["i", "go", "hospital", "tomorrow"], "I will go to the hospital tomorrow."),
    (["doctor", "give", "medicine"], "The doctor gives medicine."),
    (["i", "want", "water"], "I want water."),
    (["yes"], "Yes."),
    (["no"], "No."),
    (["pain", "head"], "I have a headache."),
    (["pain", "chest"], "I have pain in my chest."),
    (["very", "weak"], "I am very weak."),
    (["little", "pain"], "I have a little pain."),
    (["i", "cannot", "sleep"], "I cannot sleep."),
    (["i", "can", "walk"], "I can walk."),
    (["where", "pain"], "Where is the pain?"),
    (["i", "need", "water", "please"], "Please, I need water."),
]

DROP_CHECK_CASES = [
    ["i", "medicine", "money"],
    ["i", "family", "hospital"],
    ["i", "friend", "hospital", "today"],
    ["i", "bed", "tired"],
    ["medicine", "bad"],
    ["she", "patient", "hospital"],
    ["i", "cough", "night", "weak"],
    ["patient", "bed", "weak"],
    ["father", "doctor"],
    ["doctor", "medicine", "morning"],
]


def test_rules_build_exact_sentences():
    for glosses, expected in CASES:
        text, source = S.build(glosses, use_llm=False)
        assert source == "rules", (glosses, source)
        assert text == expected, (glosses, text, expected)


# Some glosses are deliberately re-worded in the sentence (BAD -> "not well",
# HOT -> "fever"), so presence is checked against these synonym groups.
SYNONYMS = {
    "bad": ("not well",),
    "hot": ("fever",),
    "cold": ("cold", "chill"),
    "good": ("better", "well"),
}


def _appears(word, text):
    stem = word.split("_")[0]
    candidates = {stem, stem[:3]} | set(SYNONYMS.get(stem, ()))
    return any(candidate and candidate in text.lower() for candidate in candidates)


def test_rules_never_drop_a_sign():
    for glosses in DROP_CHECK_CASES:
        text, source = S.build(glosses, use_llm=False)
        assert source == "rules"
        assert text, glosses
        for word in glosses:
            assert _appears(word, text), (glosses, word, text)


def test_idle_and_empty_sequences_are_filtered():
    assert S.build([], use_llm=False) == ("", "none")
    text, source = S.build(["idle", "idle"], use_llm=False)
    assert (text, source) == ("", "none")

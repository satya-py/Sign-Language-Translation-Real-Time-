
from translation import translate_sentence

english = "Anadir, come tomorrow."

print("\nEnglish:")
print(english)

print("\nHindi:")
print(translate_sentence(english, "hindi"))

print("\nTelugu:")
print(translate_sentence(english, "telugu"))

print("\nEnglish selected:")
print(translate_sentence(english, "english"))

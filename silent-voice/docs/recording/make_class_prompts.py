"""Generate distinct sentence prompts containing the supplied vocabulary."""
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
WORDS = """afternoon alive alright baby bad bathroom bed big_large blind boy call cold come cough dead deaf diabetes doctor
drink eat evening family fast father fever finish friday friend girl give good good_morning good_night grandfather
grandmother he headache healthy hello hospital hot house how_are_you i idle man market medicine minute monday money
month morning mother nausea night no old patient runny_nose saturday school she sick slow small_little sore_throat
stomach_ache strong sunday telephone thank_you they thursday time tired today tomorrow trouble_breathing tuesday
we wednesday weak week woman yesterday you young""".split()

SPECIAL = {
    "big_large": ["The room is big and the window is large.", "The large bag is too big for me."],
    "small_little": ["The little bag is small enough to carry.", "I need a small cup and a little water."],
    "idle": ["The computer stays idle during the call.", "The machine was idle yesterday."],
    "trouble_breathing": ["The patient has trouble breathing.", "He reported trouble breathing this morning."],
    "how_are_you": ["Hello, how are you today?", "I asked how are you when we met."],
    "diabetes": ["The doctor discussed diabetes with my family.", "She reads about diabetes at school."],
}

CONTEXT = """afternoon|The appointment is this afternoon.
alive|The plant is still alive.
alright|I feel alright today.
baby|The baby is sleeping.
bad|The weather looks bad today.
bathroom|Where is the bathroom?
bed|Please sit on the bed.
blind|The blind man needs directions.
boy|The boy called his father.
call|Please call me tomorrow.
cold|My hands feel cold.
come|Can you come here?
cough|I have a cough.
dead|My phone battery is dead.
deaf|The deaf student uses captions.
doctor|I need to see a doctor.
drink|Would you like a drink?
eat|What did you eat today?
evening|See you this evening.
family|My family lives nearby.
fast|Please do not speak so fast.
father|My father is at home.
fever|I have a fever today.
finish|Let us finish this work.
friday|We meet on Friday.
friend|My friend will call you.
girl|The girl is waiting outside.
give|Give me a minute.
good|That sounds good to me.
grandfather|My grandfather lives with us.
grandmother|My grandmother is feeling better.
he|He is waiting for the bus.
headache|I have a headache.
healthy|She feels healthy again.
hello|Hello, can you hear me?
hospital|The hospital is nearby.
hot|The tea is too hot.
house|Our house is near the school.
i|I need some water.
man|The man is speaking to the doctor.
market|We went to the market.
medicine|The medicine is on the table.
minute|Please wait a minute.
monday|The meeting is on Monday.
money|I forgot my money.
month|We will visit next month.
morning|I woke up early this morning.
mother|My mother called me today.
nausea|The patient reported nausea.
night|I slept well last night.
no|No, I am still waiting.
old|The old building is closed.
patient|The patient needs help.
runny_nose|I have a runny nose.
saturday|Are you free on Saturday?
school|The school opens tomorrow.
she|She is at the hospital.
sick|I feel sick today.
slow|Please speak slowly and clearly.
sore_throat|My throat feels sore.
stomach_ache|The child has a stomach ache.
strong|The signal looks strong.
sunday|We will meet on Sunday.
telephone|The telephone is ringing.
thank_you|Thank you for your help.
they|They will arrive tomorrow.
thursday|The call is on Thursday.
time|What time is the meeting?
tired|I feel tired after work.
today|Are you working today?
tomorrow|I will call tomorrow.
tuesday|The visit is on Tuesday.
we|We are ready to begin.
wednesday|She comes here every Wednesday.
weak|The signal is weak.
week|I will be back next week.
woman|The woman is waiting outside.
yesterday|We finished the work yesterday.
you|Can you hear me clearly?"""


def examples(label):
    if label in SPECIAL:
        return SPECIAL[label]
    word = label.replace("_", " ")
    return [f"I heard the words {word} yesterday.", f"Please repeat {word} for the recording."]


def main():
    rng = random.Random(42)
    base = []
    contexts = dict(line.split("|", 1) for line in CONTEXT.splitlines())
    contexts.update({word: sentences[0] for word, sentences in SPECIAL.items()})
    for word in WORDS:
        sentence = contexts.get(word, f"{word.replace('_', ' ').capitalize()}!")
        base.extend([sentence, f"Yesterday I heard this: {sentence}",
                     f"Please remember what I said. {sentence}"])
    rng.shuffle(base)
    # Add the original conversational prompts for natural sentence variety.
    original = []
    for name in ("session1.txt", "session2.txt", "session3_test.txt"):
        original.extend(line.split("\t", 1)[1].strip().replace("Austin", "Satyabrata")
                        for line in (HERE / name).read_text(encoding="utf8").splitlines() if "\t" in line)
    pool = list(dict.fromkeys(base + original))
    # Distribute vocabulary examples across all three sessions, with no identical sentences.
    selected = list(dict.fromkeys(base))
    extras = [s for s in pool if s not in selected]
    rng.shuffle(extras)
    selected = (selected + extras)[:600]
    if len(selected) != 600:
        raise ValueError("Need 600 distinct prompts")
    rng.shuffle(selected)
    offset = 0
    for session, count, name in [(1, 250, "session1.txt"), (2, 250, "session2.txt"), (3, 100, "session3_test.txt")]:
        lines = [f"s{session}_{i:03d}\t{s}" for i, s in enumerate(selected[offset:offset+count], 1)]
        (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf8")
        offset += count


if __name__ == "__main__":
    main()

"""
make_word_logic_v2.py  --  word-problem and logic data with MANY wordings per problem type.

What changed compared with make_word_logic.py:
  * every word-problem type has 3-7 sentence frames instead of exactly one;
  * the logic data has balanced yes/no answers (about 50/50 instead of about 69% yes);
  * the Work line of every logic row restates the premises instead of being a fixed sentence
    that gives the answer away;
  * more logic forms (modus tollens, affirming the consequent, reversed "all" statements,
    chains of 3-4 people given in shuffled order);
  * more names, items and groups;
  * the questions in reasoning_eval.jsonl and math_eval.jsonl are excluded.

The eval wording is NOT copied. reasoning_eval.jsonl has to stay a held-out test of whether the
model generalises to wording it has not trained on, so please never add its sentences here.

Outputs (the old files are left untouched):
    data/raw/word_problems_v2.jsonl    categories word_add, word_sub, word_mul, word_div, word_two_step
    data/raw/logic_synth_v2.jsonl      categories logic_order, logic_deduction, logic_conditional

Usage (from C:\\Work\\SLM):
    python scripts\\make_word_logic_v2.py --n-word 20000 --n-logic 20000     (small test run)
    python scripts\\make_word_logic_v2.py                                    (full 2M + 2M)
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random()

NAMES = list(dict.fromkeys([
    "Ava", "Ben", "Mia", "Omar", "Zara", "Leo", "Sara", "Noah", "Iris", "Adam", "Lina", "Ravi",
    "Nora", "Eli", "Maya", "Hana", "Tariq", "Elena", "Kofi", "Yuki", "Sam", "Priya", "Hugo",
    "Amira", "Jonas", "Lucia", "Dev", "Freya", "Karim", "Tessa", "Milo", "Anya", "Bilal",
    "Cora", "Idris", "Nina", "Otto", "Rosa", "Theo", "Vera",
    "Noor", "Zain", "Aisha", "Hamza", "Fatima", "Ali", "Sana", "Hira", "Imran", "Layla", "Yusuf",
    "Mina", "Arjun", "Anika", "Rohan", "Sofia", "Mateo", "Chloe", "Liam", "Emma", "Jack", "Ella",
    "Owen", "Ruby", "Finn", "Grace", "Jin", "Mei", "Hiro", "Sora", "Amara", "Kwame", "Zuri",
    "Tomas", "Ines", "Pablo", "Elif", "Emre", "Dara", "Nadia", "Sami", "Leila", "Oscar", "Pia",
    "Rafa", "Selma", "Tobias", "Uma", "Viktor", "Yara", "Zeno", "Alma", "Boris", "Carmen",
    "Dmitri", "Esme", "Farid", "Gita", "Hector", "Ilse", "Jamal", "Kira", "Luca", "Maren",
    "Nico", "Opal", "Petra", "Quinn", "Rhea", "Soren", "Talia", "Ugo", "Vikram", "Willa",
]))
ITEMS = ["apples", "books", "pencils", "oranges", "bottles", "stickers", "notebooks", "marbles",
         "tickets", "cups", "packets", "cards", "coins", "stamps", "balloons", "candles", "buttons",
         "magnets", "markers", "plates", "keys", "seeds", "shells", "badges"]
UNITS = ["rupees", "kilometers", "meters", "minutes", "liters", "pages"]
GROUPS = ["musicians", "athletes", "artists", "students", "gardeners", "pilots", "nurses", "chefs",
          "divers", "writers", "swimmers", "teachers", "drivers", "engineers", "farmers", "painters",
          "singers", "scientists", "dancers", "builders"]
PROPERTIES = ["a badge", "a notebook", "a special pass", "a blue uniform", "a place on the morning team",
              "a library card", "a red scarf", "a locker key", "a parking permit", "a green badge",
              "a membership card", "a yellow helmet", "a travel pass", "a front-row seat",
              "a signed form", "a voting card"]
# plural -> singular, grouped by the (true) biological class
ANIMAL_CLASSES = {
    "mammals": {"foxes": "fox", "whales": "whale", "elephants": "elephant", "horses": "horse",
                "rabbits": "rabbit", "wolves": "wolf", "bears": "bear", "seals": "seal",
                "camels": "camel", "tigers": "tiger", "zebras": "zebra", "otters": "otter",
                "goats": "goat"},
    "birds": {"eagles": "eagle", "owls": "owl", "penguins": "penguin", "parrots": "parrot",
              "swans": "swan", "crows": "crow", "ducks": "duck", "hawks": "hawk"},
    "reptiles": {"turtles": "turtle", "lizards": "lizard", "snakes": "snake",
                 "crocodiles": "crocodile", "geckos": "gecko"},
    "fish": {"sharks": "shark", "eels": "eel", "minnows": "minnow", "stingrays": "stingray",
             "seahorses": "seahorse"},
}
ANIMAL_SINGULAR = {a: sg for group in ANIMAL_CLASSES.values() for a, sg in group.items()}
ANIMAL_CLASS = {a: c for c, group in ANIMAL_CLASSES.items() for a in group}
ANIMALS = list(ANIMAL_SINGULAR)
GENERAL_PARENTS = [("animals", "animal"), ("living things", "living thing"), ("creatures", "creature")]
CLASS_PARENTS = {"mammals": ("mammals", "mammal"), "birds": ("birds", "bird"),
                 "reptiles": ("reptiles", "reptile"), "fish": ("fish", "fish")}
YN = ["Answer yes or no.", "Reply with yes or no.", "Give a yes or no answer.", "Please answer yes or no.",
      "Respond with yes or no.", "Answer with yes or no."]
CONCLUDE = ["Can we conclude that {s}?", "Does it follow that {s}?", "Is it certain that {s}?",
            "Must it be true that {s}?", "Is it necessarily true that {s}?", "Can we be sure that {s}?"]


_PLURAL_WORDS = "|".join(ITEMS + UNITS)
_ONE_NOUN = re.compile(rf"\b1 ((?:more )?)({_PLURAL_WORDS})\b")


def fix_plural(q):
    """'1 stickers' -> '1 sticker', '1 were' -> '1 was'."""
    q = _ONE_NOUN.sub(lambda m: f"1 {m.group(1)}{m.group(2)[:-1]}", q)
    q = q.replace("1 loose ones", "1 loose one").replace("1 additional ones", "1 additional one")
    q = re.sub(r"\b(1(?: [a-z]+)?) were\b", r"\1 was", q)
    return q


def make_record(category, question, work, answer):
    question = fix_plural(question)
    return {"text": f"Question: {question}\nWork: {work}\nAnswer: {answer}",
            "category": category, "question": question, "answer": str(answer)}


def cap(s):
    return s[0].upper() + s[1:]


def art(word):
    return "an" if word[0] in "aeiou" else "a"


# ------------------------------------------------------------------ word problems
ADD_FRAMES = [
    "{name} has {a} {item}. Later, {name} gets {b} more {item}. How many {item} does {name} have now?",
    "{name} owns {a} {item} and receives {b} additional ones. What is the new total number of {item}?",
    "{name} gathered {a} {item} on Monday and {b} {item} on Tuesday. How many {item} is that in all?",
    "One box holds {a} {item}. Another box holds {b} {item}. How many {item} are in the two boxes combined?",
    "{name} had {a} {item}. A friend handed over {b} more. How many {item} does {name} have after that?",
    "What is the total if you combine {a} {item} with {b} {item}?",
    "The first shelf has {a} {item} and the second shelf has {b} {item}. How many {item} are on both shelves?",
]
ADD_UNIT_FRAMES = [
    "{name} records {a} {unit} on the first day and {b} {unit} on the second day. What is the total?",
    "The first amount is {a} {unit} and the second amount is {b} {unit}. What is the sum?",
    "{name} adds {b} {unit} to an existing {a} {unit}. What is the new total?",
]
SUB_FRAMES = [
    "A store has {a} {item}. It sells {b} of them. How many {item} remain?",
    "{name} had {a} {item} and gave {b} of them away. How many {item} does {name} have left?",
    "There were {a} {item} in a bin. {b} {item} were taken out. How many {item} are still in the bin?",
    "{name} starts with {a} {item} and loses {b}. How many does {name} end up with?",
    "Out of {a} {item}, {b} were damaged. How many {item} were not damaged?",
    "What is the difference between {a} {item} and {b} {item}?",
]
MUL_FRAMES = [
    "There are {g} boxes with {e} {item} in each box. How many {item} are there altogether?",
    "{name} buys {g} bags. Each bag contains {e} {item}. How many {item} does {name} buy in total?",
    "A teacher hands out {e} {item} to each of {g} students. How many {item} are handed out?",
    "{g} rows each have {e} {item}. How many {item} are in all the rows?",
    "Each tray holds {e} {item}. How many {item} fit on {g} trays?",
    "{name} packs {e} {item} into every crate and fills {g} crates. How many {item} is that?",
]
DIV_FRAMES = [
    "{t} {item} are shared equally among {p} people. How many {item} does each person get?",
    "{name} splits {t} {item} into {p} equal piles. How many {item} are in each pile?",
    "{t} {item} are packed into {p} identical bags with the same number in each. How many {item} go in one bag?",
    "A teacher has {t} {item} for {p} students and gives every student the same amount. How many does each student receive?",
    "If {t} {item} are divided evenly into {p} groups, how many {item} are in each group?",
    "{p} friends equally split {t} {item}. How many {item} does each friend get?",
]


def word_add():
    a, b = rng.randint(10, 900), rng.randint(10, 900)
    q = rng.choice(ADD_FRAMES).format(name=rng.choice(NAMES), item=rng.choice(ITEMS), a=a, b=b)
    return make_record("word_add", q, f"{a} + {b} = {a + b}", a + b)


def word_add_units():
    a, b = rng.randint(10, 600), rng.randint(10, 600)
    q = rng.choice(ADD_UNIT_FRAMES).format(name=rng.choice(NAMES), unit=rng.choice(UNITS), a=a, b=b)
    return make_record("word_add", q, f"{a} + {b} = {a + b}", a + b)


def word_sub():
    a = rng.randint(30, 950)
    b = rng.randint(1, a)
    q = rng.choice(SUB_FRAMES).format(name=rng.choice(NAMES), item=rng.choice(ITEMS), a=a, b=b)
    return make_record("word_sub", q, f"{a} - {b} = {a - b}", a - b)


def word_mul():
    g, e = rng.randint(2, 40), rng.randint(2, 60)
    q = rng.choice(MUL_FRAMES).format(name=rng.choice(NAMES), item=rng.choice(ITEMS), g=g, e=e)
    return make_record("word_mul", q, f"{g} * {e} = {g * e}", g * e)


def word_div():
    p, e = rng.randint(2, 25), rng.randint(2, 60)
    q = rng.choice(DIV_FRAMES).format(name=rng.choice(NAMES), item=rng.choice(ITEMS), t=p * e, p=p)
    return make_record("word_div", q, f"{p * e} / {p} = {e}", e)


def word_two_step():
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.choice(["mul_sub", "add_sub", "sub_add", "mul_add"])
    if kind == "mul_sub":
        g, e = rng.randint(2, 20), rng.randint(3, 30)
        t = g * e
        used = rng.randint(1, t - 1)
        q = (f"{name} buys {g} packs of {item}, with {e} {item} in each pack. "
             f"{name} then gives away {used} {item}. How many {item} are left?")
        return make_record("word_two_step", q, f"{g} * {e} = {t}; {t} - {used} = {t - used}", t - used)
    if kind == "add_sub":
        a, b = rng.randint(10, 300), rng.randint(10, 300)
        c = rng.randint(1, a + b - 1)
        q = (f"{name} has {a} {item}. {name} buys {b} more and then loses {c}. "
             f"How many {item} does {name} have now?")
        return make_record("word_two_step", q, f"{a} + {b} = {a + b}; {a + b} - {c} = {a + b - c}", a + b - c)
    if kind == "sub_add":
        a = rng.randint(30, 500)
        b = rng.randint(1, a)
        c = rng.randint(5, 300)
        q = (f"A shop starts the day with {a} {item}, sells {b}, then receives a delivery of {c}. "
             f"How many {item} are in the shop now?")
        return make_record("word_two_step", q, f"{a} - {b} = {a - b}; {a - b} + {c} = {a - b + c}", a - b + c)
    g, e, extra = rng.randint(2, 20), rng.randint(3, 30), rng.randint(1, 50)
    q = (f"{name} makes {g} bundles with {e} {item} each, then adds {extra} loose ones. "
         f"How many {item} does {name} have?")
    return make_record("word_two_step", q, f"{g} * {e} = {g * e}; {g * e} + {extra} = {g * e + extra}",
                       g * e + extra)


WORD_GENERATORS = [(word_add, 0.20), (word_add_units, 0.06), (word_sub, 0.18), (word_mul, 0.20),
                   (word_div, 0.18), (word_two_step, 0.18)]


# ------------------------------------------------------------------ logic problems
# (lesser comparative, greater comparative, least, greatest, noun)
ORDER_ATTRS = [
    ("shorter", "taller", "shortest", "tallest", "height"),
    ("younger", "older", "youngest", "oldest", "age"),
    ("slower", "faster", "slowest", "fastest", "speed"),
    ("lighter", "heavier", "lightest", "heaviest", "weight"),
]


def _concl(statement):
    return rng.choice(CONCLUDE).format(s=statement)


def logic_order():
    n = rng.choice([3, 3, 3, 4, 4, 5])
    lesser, greater, least, greatest, noun = rng.choice(ORDER_ATTRS)
    people = rng.sample(NAMES, n)            # people[0] has the least ... people[-1] the most
    pairs = [(i, i + 1) for i in range(n - 1)]
    if rng.random() < 0.2:                   # one extra statement that is implied by the chain
        i = rng.randrange(n - 2)
        pairs.append((i, rng.randrange(i + 2, n)))
    statements = []
    for i, j in pairs:
        lo, hi = people[i], people[j]
        statements.append(rng.choice([f"{lo} is {lesser} than {hi}", f"{hi} is {greater} than {lo}"]))
    if rng.random() < 0.5:
        rng.shuffle(statements)
    options = [
        (f"Who is the {greatest}?", people[-1], f"the {greatest}"),
        (f"Who is the {least}?", people[0], f"the {least}"),
        (f"Who is the second {greatest}?", people[-2], f"the second {greatest}"),
        (f"Who is the second {least}?", people[1], f"the second {least}"),
    ]
    if n % 2 == 1:
        options.append((f"Who is in the middle by {noun}?", people[n // 2], "in the middle"))
    question, answer, ask_word = rng.choice(options)
    prefix = rng.choice(["", "", "Here is what we know. "])
    q = prefix + ". ".join(statements) + ". " + question
    chain = " < ".join(people)
    return make_record("logic_order", q, f"{chain} in {noun}, so {answer} is {ask_word}", answer)


def _rule(g, p):
    return rng.choice([f"Every member of the {g} group has {p}.",
                       f"Each member of the {g} group has {p}.",
                       f"Everyone in the {g} group has {p}."])


def ded_member_yes():
    g, p, n = rng.choice(GROUPS), rng.choice(PROPERTIES), rng.choice(NAMES)
    member = rng.choice([f"{n} is a member of the {g} group.", f"{n} belongs to the {g} group."])
    q = f"{_rule(g, p)} {member} Does {n} have {p}? {rng.choice(YN)}"
    return make_record("logic_deduction", q, f"{n} is a member of the {g} group, and every member has {p}, so {n} has {p}.", "yes")


def ded_contrapositive():
    g, p, n = rng.choice(GROUPS), rng.choice(PROPERTIES), rng.choice(NAMES)
    q = (f"{_rule(g, p)} {n} does not have {p}. "
         f"{_concl(f'{n} is not a member of the {g} group')} {rng.choice(YN)}")
    return make_record("logic_deduction", q, f"Every member has {p} and {n} lacks it, so {n} cannot be a member.", "yes")


def ded_affirm():
    g, p, n = rng.choice(GROUPS), rng.choice(PROPERTIES), rng.choice(NAMES)
    q = (f"{_rule(g, p)} {n} has {p}. "
         f"{_concl(f'{n} is a member of the {g} group')} {rng.choice(YN)}")
    return make_record("logic_deduction", q,
                       f"The rule says members have {p}, but it does not say that only members have {p}, "
                       f"so membership is not established.", "no")


def ded_exclusion():
    a, b = rng.sample(ANIMALS, 2)
    n = rng.choice(NAMES)
    sa, sb = ANIMAL_SINGULAR[a], ANIMAL_SINGULAR[b]
    if rng.random() < 0.5:          # "No A are B" says the same as "No B are A"
        sa, sb = sb, sa
    q = f"No {a} are {b}. {n} is {art(sa)} {sa}. Is {n} {art(sb)} {sb}? {rng.choice(YN)}"
    work = f"No {a} are {b}, and {n} is {art(sa)} {sa}, so {n} is not {art(sb)} {sb}."
    if sa == ANIMAL_SINGULAR[b]:
        work = f"No {a} are {b}, so nothing is both. {n} is {art(sa)} {sa}, so {n} is not {art(sb)} {sb}."
    return make_record("logic_deduction", q, work, "no")


def _parent_options(an):
    return GENERAL_PARENTS + [CLASS_PARENTS[ANIMAL_CLASS[an]]]


def ded_syllogism():
    an, n = rng.choice(ANIMALS), rng.choice(NAMES)
    pp, ps = rng.choice(_parent_options(an))
    s = ANIMAL_SINGULAR[an]
    q = f"All {an} are {pp}. {n} is {art(s)} {s}. Is {n} {art(ps)} {ps}? {rng.choice(YN)}"
    return make_record("logic_deduction", q, f"All {an} are {pp} and {n} is {art(s)} {s}, so {n} is {art(ps)} {ps}.", "yes")


def ded_reverse():
    an, n = rng.choice(ANIMALS), rng.choice(NAMES)
    pp, ps = rng.choice(_parent_options(an))
    s = ANIMAL_SINGULAR[an]
    claim = f"{n} is {art(s)} {s}"
    q = f"All {an} are {pp}. {n} is {art(ps)} {ps}. {_concl(claim)} {rng.choice(YN)}"
    return make_record("logic_deduction", q, f"All {an} are {pp}, but not every one of the {pp} is {art(s)} {s}, so it does not follow that {claim}.", "no")


def _animal_chain():
    an, n = rng.choice(ANIMALS), rng.choice(NAMES)
    s = ANIMAL_SINGULAR[an]
    cp, cs = CLASS_PARENTS[ANIMAL_CLASS[an]]
    gp, gs = rng.choice(GENERAL_PARENTS)
    rules = [f"All {an} are {cp}.", f"All {cp} are {gp}."]
    if rng.random() < 0.5:
        rules.reverse()
    return an, n, s, cp, gp, gs, " ".join(rules)


def ded_chain():
    an, n, s, cp, gp, gs, rules = _animal_chain()
    q = f"{rules} {n} is {art(s)} {s}. Is {n} {art(gs)} {gs}? {rng.choice(YN)}"
    work = (f"All {an} are {cp} and all {cp} are {gp}, so all {an} are {gp}. "
            f"{n} is {art(s)} {s}, so {n} is {art(gs)} {gs}.")
    return make_record("logic_deduction", q, work, "yes")


def ded_chain_reverse():
    an, n, s, cp, gp, gs, rules = _animal_chain()
    claim = f"{n} is {art(s)} {s}"
    q = f"{rules} {n} is {art(gs)} {gs}. {_concl(claim)} {rng.choice(YN)}"
    work = (f"All {an} are {cp} and all {cp} are {gp}, but not every one of the {gp} is {art(s)} {s}, "
            f"so it does not follow that {claim}.")
    return make_record("logic_deduction", q, work, "no")


# (P, not P, Q, not Q); every "not" form is the exact negation of its positive form
COND = [
    ("{n} studies", "{n} does not study", "{n} passes the test", "{n} does not pass the test"),
    ("{n} sets an alarm", "{n} does not set an alarm", "{n} wakes up on time", "{n} does not wake up on time"),
    ("{n} charges the phone", "{n} does not charge the phone", "the phone has power", "the phone has no power"),
    ("{n} locks the door", "{n} does not lock the door", "the door is secured", "the door is not secured"),
    ("{n} waters the plants", "{n} does not water the plants", "the plants stay healthy", "the plants do not stay healthy"),
    ("{n} takes the bus", "{n} does not take the bus", "{n} arrives at school", "{n} does not arrive at school"),
    ("it rains", "it does not rain", "the street is wet", "the street is not wet"),
    ("{n} practices daily", "{n} does not practice daily", "{n} improves", "{n} does not improve"),
    ("{n} eats breakfast", "{n} does not eat breakfast", "{n} has energy", "{n} does not have energy"),
    ("{n} wears a coat", "{n} does not wear a coat", "{n} stays warm", "{n} does not stay warm"),
    ("{n} brings an umbrella", "{n} does not bring an umbrella", "{n} stays dry", "{n} does not stay dry"),
    ("{n} finishes the homework", "{n} does not finish the homework", "{n} gets a sticker", "{n} does not get a sticker"),
    ("{n} saves money", "{n} does not save money", "{n} can buy the bike", "{n} cannot buy the bike"),
    ("{n} feeds the cat", "{n} does not feed the cat", "the cat is happy", "the cat is not happy"),
    ("{n} turns on the heater", "{n} does not turn on the heater", "the room is warm", "the room is not warm"),
    ("{n} presses the button", "{n} does not press the button", "the light turns on", "the light does not turn on"),
    ("{n} opens the window", "{n} does not open the window", "the room gets fresh air", "the room does not get fresh air"),
    ("{n} reads the instructions", "{n} does not read the instructions", "{n} builds the shelf correctly", "{n} does not build the shelf correctly"),
    ("{n} waters the garden", "{n} does not water the garden", "the garden grows", "the garden does not grow"),
    ("{n} sharpens the pencil", "{n} does not sharpen the pencil", "the pencil writes clearly", "the pencil does not write clearly"),
    ("the battery is full", "the battery is not full", "the toy moves", "the toy does not move"),
    ("the sun shines", "the sun does not shine", "the pool is warm", "the pool is not warm"),
    ("it snows", "it does not snow", "the school closes", "the school does not close"),
    ("the alarm rings", "the alarm does not ring", "the guard wakes up", "the guard does not wake up"),
    ("the oven is hot", "the oven is not hot", "the bread bakes", "the bread does not bake"),
    ("the team wins", "the team does not win", "the fans celebrate", "the fans do not celebrate"),
    ("the train is on time", "the train is not on time", "{n} reaches work early", "{n} does not reach work early"),
    ("the shop is open", "the shop is not open", "{n} buys milk", "{n} does not buy milk"),
    ("the tank is full", "the tank is not full", "the car can leave", "the car cannot leave"),
    ("the lamp is plugged in", "the lamp is not plugged in", "the lamp glows", "the lamp does not glow"),
    ("the bridge is closed", "the bridge is not closed", "traffic takes the long road", "traffic does not take the long road"),
    ("the key is in the lock", "the key is not in the lock", "the door opens", "the door does not open"),
    ("{n} stretches before running", "{n} does not stretch before running", "{n} avoids injury", "{n} does not avoid injury"),
    ("{n} sleeps early", "{n} does not sleep early", "{n} feels rested", "{n} does not feel rested"),
    ("{n} joins the club", "{n} does not join the club", "{n} meets new friends", "{n} does not meet new friends"),
    ("{n} cleans the room", "{n} does not clean the room", "the room is tidy", "the room is not tidy"),
    ("{n} calls the plumber", "{n} does not call the plumber", "the leak gets fixed", "the leak does not get fixed"),
    ("{n} submits the form", "{n} does not submit the form", "{n} is registered", "{n} is not registered"),
    ("{n} pays the fee", "{n} does not pay the fee", "{n} receives a ticket", "{n} does not receive a ticket"),
]

# (A, B, C, not A, not C) for rules "if A then B" and "if B then C"
CHAINS = [
    ("{n} studies hard", "{n} understands the lesson", "{n} passes the test", "{n} does not study hard", "{n} does not pass the test"),
    ("it rains", "the river rises", "the road floods", "it does not rain", "the road does not flood"),
    ("{n} saves money", "{n} has enough for a bike", "{n} buys the bike", "{n} does not save money", "{n} does not buy the bike"),
    ("the power goes out", "the fridge stops", "the milk spoils", "the power does not go out", "the milk does not spoil"),
    ("{n} trains daily", "{n} gets stronger", "{n} wins the race", "{n} does not train daily", "{n} does not win the race"),
    ("the seed gets water", "the seed sprouts", "the plant grows", "the seed does not get water", "the plant does not grow"),
    ("{n} sets an alarm", "{n} wakes up early", "{n} catches the bus", "{n} does not set an alarm", "{n} does not catch the bus"),
    ("the dam breaks", "the valley fills with water", "the village is evacuated", "the dam does not break", "the village is not evacuated"),
    ("{n} plants a tree", "the tree grows tall", "the yard has shade", "{n} does not plant a tree", "the yard does not have shade"),
    ("the switch is flipped", "the circuit closes", "the bulb lights up", "the switch is not flipped", "the bulb does not light up"),
]

# (A, B, not A, not B): two independent facts that can both be true
DISJ = [
    ("{n} likes tea", "{n} likes coffee", "{n} does not like tea", "{n} does not like coffee"),
    ("the red light is on", "the green light is on", "the red light is not on", "the green light is not on"),
    ("{n} brings a pen", "{n} brings a pencil", "{n} does not bring a pen", "{n} does not bring a pencil"),
    ("the shop sells apples", "the shop sells pears", "the shop does not sell apples", "the shop does not sell pears"),
    ("{n} plays the piano", "{n} plays the guitar", "{n} does not play the piano", "{n} does not play the guitar"),
    ("the front door is open", "the back door is open", "the front door is not open", "the back door is not open"),
    ("{n} speaks French", "{n} speaks Spanish", "{n} does not speak French", "{n} does not speak Spanish"),
    ("the cake has nuts", "the cake has raisins", "the cake does not have nuts", "the cake does not have raisins"),
]


def _pick(table):
    n = rng.choice(NAMES)
    return [t.format(n=n) for t in rng.choice(table)]


def _cond():
    return _pick(COND)


def cond_modus_ponens():
    P, nP, Q, nQ = _cond()
    q = f"If {P}, then {Q}. {cap(P)}. {_concl(Q)} {rng.choice(YN)}"
    return make_record("logic_conditional", q, f"The rule is: if {P}, then {Q}. {cap(P)}, so {Q}.", "yes")


def cond_modus_tollens():
    P, nP, Q, nQ = _cond()
    q = f"If {P}, then {Q}. {cap(nQ)}. {_concl(nP)} {rng.choice(YN)}"
    return make_record("logic_conditional", q, f"The rule is: if {P}, then {Q}. But {nQ}, so it cannot be that {P}.", "yes")


def cond_deny():
    P, nP, Q, nQ = _cond()
    q = f"If {P}, then {Q}. {cap(nP)}. {_concl(nQ)} {rng.choice(YN)}"
    return make_record("logic_conditional", q, f"The rule only covers the case where {P}; it says nothing about what happens when {nP}.", "no")


def cond_affirm():
    P, nP, Q, nQ = _cond()
    q = f"If {P}, then {Q}. {cap(Q)}. {_concl(P)} {rng.choice(YN)}"
    return make_record("logic_conditional", q, f"The rule is: if {P}, then {Q}. It does not work backwards, so knowing that {Q} does not show that {P}.", "no")


def _rules(A, B, C):
    rules = [f"If {A}, then {B}.", f"If {B}, then {C}."]
    if rng.random() < 0.5:
        rules.reverse()
    return " ".join(rules)


def chain_forward():
    A, B, C, nA, nC = _pick(CHAINS)
    q = f"{_rules(A, B, C)} {cap(A)}. {_concl(C)} {rng.choice(YN)}"
    return make_record("logic_conditional", q, f"If {A}, then {B}; if {B}, then {C}. {cap(A)}, so {B}, and so {C}.", "yes")


def chain_backward():
    A, B, C, nA, nC = _pick(CHAINS)
    q = f"{_rules(A, B, C)} {cap(nC)}. {_concl(nA)} {rng.choice(YN)}"
    work = (f"If {A}, then {B}; if {B}, then {C}. But {nC}, so it cannot be that {B}, "
            f"and so it cannot be that {A}.")
    return make_record("logic_conditional", q, work, "yes")


def chain_affirm():
    A, B, C, nA, nC = _pick(CHAINS)
    q = f"{_rules(A, B, C)} {cap(C)}. {_concl(A)} {rng.choice(YN)}"
    work = f"If {A}, then {B}; if {B}, then {C}. The rules only run forwards, so knowing that {C} does not show that {A}."
    return make_record("logic_conditional", q, work, "no")


def chain_deny():
    A, B, C, nA, nC = _pick(CHAINS)
    q = f"{_rules(A, B, C)} {cap(nA)}. {_concl(nC)} {rng.choice(YN)}"
    work = f"The rules only cover the case where {A}; they say nothing about what happens when {nA}."
    return make_record("logic_conditional", q, work, "no")


def _disj():
    A, B, nA, nB = _pick(DISJ)
    if rng.random() < 0.5:
        A, B, nA, nB = B, A, nB, nA
    return A, B, nA, nB


def dis_yes():
    A, B, nA, nB = _disj()
    q = f"At least one of these is true: {A}, or {B}. {cap(nA)}. {_concl(B)} {rng.choice(YN)}"
    return make_record("logic_disjunction", q, f"At least one of these is true: {A}, or {B}. But {nA}, so {B}.", "yes")


def dis_no():
    A, B, nA, nB = _disj()
    q = f"At least one of these is true: {A}, or {B}. {cap(A)}. {_concl(nB)} {rng.choice(YN)}"
    work = f"At least one is true and both can be true, so knowing that {A} does not show that {nB}."
    return make_record("logic_disjunction", q, work, "no")


# yes and no answers are balanced: the "yes" weights and the "no" weights each add up to 0.40
LOGIC_GENERATORS = [
    (logic_order, 0.20),
    # yes
    (ded_member_yes, 0.05), (ded_contrapositive, 0.05), (ded_syllogism, 0.04), (ded_chain, 0.03),
    (cond_modus_ponens, 0.06), (cond_modus_tollens, 0.06),
    (chain_forward, 0.035), (chain_backward, 0.035), (dis_yes, 0.04),
    # no
    (ded_affirm, 0.05), (ded_exclusion, 0.05), (ded_reverse, 0.04), (ded_chain_reverse, 0.03),
    (cond_deny, 0.06), (cond_affirm, 0.06),
    (chain_affirm, 0.035), (chain_deny, 0.035), (dis_no, 0.04),
]


# ------------------------------------------------------------------ writing
def normalize_question(q):
    return " ".join(str(q).strip().lower().split())


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_signature(q):
    """Ordered tuple of the numbers in a question (None if fewer than 2)."""
    nums = NUM_RE.findall(str(q))
    return tuple(nums) if len(nums) >= 2 else None


def load_excluded():
    questions = {   # question -> answer
        "What is 3 + 4?": "7", "What is 14 * 6?": "84",
        "Which number is larger, 61 or 38?": "61",
        "What comes next: 5, 8, 11, 14, ?": "17",
        "Ben has 8 cups. Ben buys 5 more. How many cups does Ben have now?": "13",
        "All hens are birds. Sue is a hen. Is Sue a bird? Answer yes or no.": "yes",
        "No cows are fish. Sue is a cow. Is Sue a fish? Answer yes or no.": "no",
    }
    for rel in ("eval_data/math_eval.jsonl", "eval_data/reasoning_eval.jsonl"):
        path = ROOT / rel
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        questions[obj["question"]] = obj.get("answer")
                    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                        pass
        else:
            print(f"WARNING: evaluation file not found: {path}")
    excluded = {normalize_question(q) for q in questions}
    sigs = {}   # numbers tuple -> set of eval answers (None = unknown)
    for q, ans in questions.items():
        sig = numbers_signature(q)
        if sig:
            ans = None if ans is None else str(ans).strip().lower()
            sigs.setdefault(sig, set()).add(ans)
    return excluded, sigs


def write_dataset(path, count, generators, excluded, sigs, max_repeat, label):
    funcs, weights = [g for g, _ in generators], [w for _, w in generators]
    path.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = skipped_sig = skipped_dup = stall = 0
    cats, yesno, samples = Counter(), Counter(), {}
    seen = Counter()   # hash(normalized question) -> times written
    with path.open("w", encoding="utf-8") as f:
        while written < count:
            rec = rng.choices(funcs, weights=weights, k=1)[0]()
            key = normalize_question(rec["question"])
            if key in excluded:
                skipped += 1
                continue
            sig = numbers_signature(rec["question"])
            if (sig is not None and sig in sigs
                    and (None in sigs[sig] or str(rec["answer"]).strip().lower() in sigs[sig])):
                skipped_sig += 1
                continue
            h = hash(key)
            if max_repeat and seen[h] >= max_repeat:
                skipped_dup += 1
                stall += 1
                if stall > 5_000_000:
                    print(f"WARNING: question space exhausted, stopping early at {written:,} rows")
                    break
                continue
            stall = 0
            seen[h] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            cats[rec["category"]] += 1
            if rec["answer"] in ("yes", "no"):
                yesno[rec["answer"]] += 1
            if len(samples.setdefault(rec["category"], [])) < 2:   # keep two examples per category to print
                samples[rec["category"]].append(rec["text"])
    print(f"\n{label}: wrote {written:,} rows to {path}")
    print(f"  distinct questions: {len(seen):,} of {written:,}")
    print(f"  skipped: {skipped} exact eval matches, {skipped_sig} number-signature matches, "
          f"{skipped_dup} over repeat cap")
    print("  rows per category:", dict(cats))
    if yesno:
        print(f"  yes/no balance: yes {yesno['yes']:,}  no {yesno['no']:,}  (yes share {100 * yesno['yes'] / sum(yesno.values()):.1f}%)")
    for cat, texts in sorted(samples.items()):
        for t in texts:
            print(f"  [{cat}] " + t.replace("\n", " | "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-word", type=int, default=2_000_000)
    ap.add_argument("--n-logic", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--word-out", default="data/raw/word_problems_v2.jsonl")
    ap.add_argument("--logic-out", default="data/raw/logic_synth_v2.jsonl")
    ap.add_argument("--max-repeat", type=int, default=0,
                    help="max times one identical question may appear (0 = unlimited)")
    args = ap.parse_args()
    rng.seed(args.seed)
    excluded, sigs = load_excluded()
    print(f"Loaded {len(excluded)} questions to exclude.")
    write_dataset(ROOT / args.word_out, args.n_word, WORD_GENERATORS, excluded, sigs, args.max_repeat, "Word problems v2")
    write_dataset(ROOT / args.logic_out, args.n_logic, LOGIC_GENERATORS, excluded, sigs, args.max_repeat, "Logic v2")


if __name__ == "__main__":
    main()
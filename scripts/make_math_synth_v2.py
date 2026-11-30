"""
make_math_synth_v2.py

Expanded synthetic mathematics dataset generator for EdgeLM.

Default:
    2,000,000 examples

Output:
    data/raw/math_synth_v2.jsonl

Categories:
    1. Addition
    2. Subtraction
    3. Multiplication
    4. Division
    5. Number comparison
    6. Number sequences
    7. Place value
    8. Multi-step arithmetic
    9. Fractions
   10. Decimals
   11. Percentages
   12. Factors and multiples
   13. Exponents
   14. Basic algebra

Run from C:\\Work\\SLM:

    python scripts\\make_math_synth_v2.py

Small test:

    python scripts\\make_math_synth_v2.py --n-examples 10000

Custom seed:

    python scripts\\make_math_synth_v2.py --seed 777

Custom output:

    python scripts\\make_math_synth_v2.py --out data/raw/math_synth_v2.jsonl
"""

import argparse
import json
import math
import random
import re

from collections import Counter
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EVAL_FILES = [
    "eval_data/math_eval.jsonl",
    "eval_data/reasoning_eval.jsonl",
]

DEFAULT_OUT = "data/raw/math_synth_v2.jsonl"
DEFAULT_N = 2_000_000
DEFAULT_SEED = 20261201

rng = random.Random()


# ================================================================
# Utilities
# ================================================================

def rand_num(max_digits=3):
    digits = rng.randint(1, max_digits)
    low = 0 if digits == 1 else 10 ** (digits - 1)
    return rng.randint(low, 10 ** digits - 1)


def rand_pos(max_digits=3):
    """Like rand_num but never returns 0."""
    n = rand_num(max_digits)
    while n == 0:
        n = rand_num(max_digits)
    return n


def lcm(a, b):
    return a * b // math.gcd(a, b)


PLACE_NAMES = {
    1: "ones", 10: "tens", 100: "hundreds", 1000: "thousands",
    10000: "ten thousands", 100000: "hundred thousands",
}


def place_values(n):
    """Return non-zero place-value components."""
    s = str(n)
    width = len(s)

    return [
        int(d) * (10 ** (width - i - 1))
        for i, d in enumerate(s)
        if d != "0"
    ]


def fmt_fraction(x):
    x = Fraction(x)
    return (
        str(x.numerator)
        if x.denominator == 1
        else str(x)
    )


def fmt_decimal(x):
    return f"{x:.4f}".rstrip("0").rstrip(".")


def make(q, work, answer):
    return {
        "question": q,
        "work": work,
        "answer": str(answer),
    }


# ================================================================
# 1. Addition
# ================================================================

def gen_add():
    a, b = rand_num(4), rand_num(4)
    answer = a + b

    expr = f"{a} + {b}"

    q = rng.choice([
        f"What is {expr}?",
        f"Compute {expr}.",
        f"Add {a} and {b}.",
        f"Find the sum of {a} and {b}.",
    ])

    width = max(len(str(a)), len(str(b)))

    pa = [int(d) * 10 ** (width - i - 1) for i, d in enumerate(str(a).zfill(width))]
    pb = [int(d) * 10 ** (width - i - 1) for i, d in enumerate(str(b).zfill(width))]

    cols = [(x, y) for x, y in zip(pa, pb) if x or y]

    if not cols:
        work = f"{expr} = {answer}"
    else:
        pairs = " + ".join(f"({x} + {y})" for x, y in cols)
        sums = " + ".join(str(x + y) for x, y in cols)
        work = f"{expr} = {pairs} = {sums} = {answer}"

    return make(q, work, answer)


# ================================================================
# 2. Subtraction
# ================================================================

def gen_sub():
    a, b = rand_num(4), rand_num(4)
    a, b = max(a, b), min(a, b)

    answer = a - b
    expr = f"{a} - {b}"

    q = rng.choice([
        f"What is {expr}?",
        f"Compute {expr}.",
        f"Subtract {b} from {a}.",
        f"Find the difference between {a} and {b}.",
    ])

    parts = place_values(b)

    if len(parts) == 0:
        work = f"{a} - 0 = {answer}"
    elif len(parts) == 1:
        work = f"{a} - {b} = {answer}"
    else:
        chain = " + ".join(map(str, parts))
        work = f"{a} - ({chain}) = {answer}"

    return make(q, work, answer)


# ================================================================
# 3. Multiplication
# ================================================================

def gen_mul():
    a = rand_pos(3)
    b = rng.randint(2, 99)

    answer = a * b
    expr = f"{a} * {b}"

    q = rng.choice([
        f"What is {a} multiplied by {b}?",
        f"Compute {expr}.",
        f"Multiply {a} by {b}.",
        f"Find the product of {a} and {b}.",
    ])

    parts = place_values(a)

    if len(parts) == 1:
        work = f"{expr} = {answer}"
    else:
        left = " + ".join(f"({p} * {b})" for p in parts)
        right = " + ".join(str(p * b) for p in parts)
        work = f"{expr} = {left} = {right} = {answer}"

    return make(q, work, answer)


# ================================================================
# 4. Division
# ================================================================

def gen_div():
    divisor = rng.randint(2, 99)
    quotient = rng.randint(2, 999)

    dividend = divisor * quotient

    q = rng.choice([
        f"What is {dividend} / {divisor}?",
        f"Compute {dividend} divided by {divisor}.",
        f"Divide {dividend} by {divisor}.",
        f"What is the quotient when {dividend} is divided by {divisor}?",
    ])

    work = (
        f"{dividend} / {divisor} = {quotient}; "
        f"{quotient} * {divisor} = {dividend}"
    )

    return make(q, work, quotient)


# ================================================================
# 5. Number comparison
# ================================================================

def gen_compare():
    a, b = rand_num(5), rand_num(5)

    while a == b:
        b = rand_num(5)

    if rng.random() < 0.5:
        q = f"Which number is larger, {a} or {b}?"
        answer = max(a, b)
    else:
        q = f"Which number is smaller, {a} or {b}?"
        answer = min(a, b)

    hi, lo = max(a, b), min(a, b)

    if answer == hi:
        work = f"{hi} is greater than {lo}, so the larger number is {hi}."
    else:
        work = f"{lo} is less than {hi}, so the smaller number is {lo}."

    return make(q, work, answer)


# ================================================================
# 6. Number sequences
# ================================================================

def gen_sequence():
    kind = rng.choice([
        "arithmetic",
        "arithmetic",
        "geometric",
    ])

    start = rng.randint(1, 200)

    if kind == "arithmetic":
        step = rng.randint(2, 50)
        count = rng.randint(4, 6)

        seq = [
            start + step * i
            for i in range(count)
        ]

        answer = start + step * count

        work = (
            f"Each number increases by {step}. "
            f"{seq[-1]} + {step} = {answer}"
        )

    else:
        ratio = rng.randint(2, 5)
        start = rng.randint(1, 30)
        count = rng.randint(4, 5)

        seq = [
            start * ratio ** i
            for i in range(count)
        ]

        answer = start * ratio ** count

        work = (
            f"Each number is multiplied by {ratio}. "
            f"{seq[-1]} * {ratio} = {answer}"
        )

    q = (
        f"What comes next: "
        f"{', '.join(map(str, seq))}, ?"
    )

    return make(q, work, answer)


# ================================================================
# 7. Place value
# ================================================================

def gen_place_value():
    number = rng.randint(100, 999999)
    digits = str(number)

    mode = rng.choice([
        "digit",
        "expanded",
        "compose",
    ])

    if mode == "digit":
        # only ask about a non-zero digit that occurs exactly once,
        # otherwise the "place value" is ambiguous
        while True:
            number = rng.randint(100, 999999)
            digits = str(number)
            cands = [
                i for i, d in enumerate(digits)
                if d != "0" and digits.count(d) == 1
            ]
            if cands:
                break

        position = rng.choice(cands)
        digit = int(digits[position])

        place = 10 ** (len(digits) - position - 1)
        answer = digit * place

        q = (
            f"What is the place value of the digit "
            f"{digit} in {number}?"
        )

        work = (
            f"{digit} is in the {PLACE_NAMES[place]} place. "
            f"{digit} * {place} = {answer}"
        )

    elif mode == "expanded":
        parts = place_values(number)
        answer = " + ".join(map(str, parts))

        q = f"Write {number} in expanded form."
        work = f"{number} = {answer}"

    else:
        parts = place_values(number)
        answer = number

        q = (
            "What number is represented by "
            + " + ".join(map(str, parts))
            + "?"
        )

        work = (
            " + ".join(map(str, parts))
            + f" = {number}"
        )

    return make(q, work, answer)


# ================================================================
# 8. Multi-step arithmetic
# ================================================================

def gen_multi_step():
    a = rng.randint(5, 100)
    b = rng.randint(2, 30)
    c = rng.randint(1, 100)

    kind = rng.choice([
        "mul_add",
        "mul_sub",
        "add_mul",
        "add_sub",
        "sub_mul",
        "div_add",
    ])

    if kind == "mul_add":
        x = a * b
        answer = x + c

        q = f"Calculate {a} * {b} + {c}."
        work = f"{a} * {b} = {x}; {x} + {c} = {answer}"

    elif kind == "mul_sub":
        x = a * b
        c = rng.randint(1, x)
        answer = x - c

        q = f"Calculate {a} * {b} - {c}."
        work = f"{a} * {b} = {x}; {x} - {c} = {answer}"

    elif kind == "add_mul":
        x = a + b
        answer = x * c

        q = f"Calculate ({a} + {b}) * {c}."
        work = f"{a} + {b} = {x}; {x} * {c} = {answer}"

    elif kind == "add_sub":
        x = a + b
        c = rng.randint(1, x)
        answer = x - c

        q = f"Calculate {a} + {b} - {c}."
        work = f"{a} + {b} = {x}; {x} - {c} = {answer}"

    elif kind == "sub_mul":
        a = max(a, b) + rng.randint(1, 20)
        x = a - b
        answer = x * c

        q = f"Calculate ({a} - {b}) * {c}."
        work = f"{a} - {b} = {x}; {x} * {c} = {answer}"

    else:
        dividend = b * c
        quotient = dividend // b
        answer = quotient + a

        q = f"Calculate {dividend} / {b} + {a}."

        work = (
            f"{dividend} / {b} = {quotient}; "
            f"{quotient} + {a} = {answer}"
        )

    return make(q, work, answer)


# ================================================================
# 9. Fractions
# ================================================================

def gen_fraction():
    kind = rng.choice([
        "add",
        "subtract",
        "multiply",
        "divide",
        "equivalent",
        "compare",
    ])

    if kind == "equivalent":
        a = rng.randint(1, 9)
        b = rng.randint(a + 1, 15)
        k = rng.randint(2, 8)

        answer = f"{a*k}/{b*k}"

        q = (
            f"Find a fraction equivalent to {a}/{b} "
            f"with denominator {b*k}."
        )

        work = (
            f"{a}/{b} = ({a}*{k})/({b}*{k}) "
            f"= {answer}"
        )

    elif kind == "compare":
        f1 = Fraction(
            rng.randint(1, 9),
            rng.randint(2, 20)
        )

        f2 = Fraction(
            rng.randint(1, 9),
            rng.randint(2, 20)
        )

        while f1 == f2:
            f2 = Fraction(
                rng.randint(1, 9),
                rng.randint(2, 20)
            )

        answer = (
            fmt_fraction(f1)
            if f1 > f2
            else fmt_fraction(f2)
        )

        q = (
            f"Which fraction is larger, "
            f"{fmt_fraction(f1)} or {fmt_fraction(f2)}?"
        )

        def approx(x):
            # "=" only when the 4-decimal value is exact, otherwise "~"
            d = f"{float(x):.4f}"
            return f"{fmt_fraction(x)} {'=' if Fraction(d) == x else '~'} {d}"

        work = f"{approx(f1)}; {approx(f2)}"

    else:
        a = Fraction(
            rng.randint(1, 20),
            rng.randint(2, 20)
        )

        b = Fraction(
            rng.randint(1, 20),
            rng.randint(2, 20)
        )

        if kind == "add":
            result = a + b
            symbol = "+"

        elif kind == "subtract":
            a, b = max(a, b), min(a, b)
            result = a - b
            symbol = "-"

        elif kind == "multiply":
            result = a * b
            symbol = "*"

        else:
            result = a / b
            symbol = "/"

        answer = fmt_fraction(result)

        sa, sb = fmt_fraction(a), fmt_fraction(b)

        if symbol == "/":
            # "1/2 / 7/15" is ambiguous, so bracket any fractional operand
            if "/" in sa:
                sa = f"({sa})"
            if "/" in sb:
                sb = f"({sb})"

        q = f"What is {sa} {symbol} {sb}?"
        work = f"{sa} {symbol} {sb} = {answer}"

    return make(q, work, answer)


# ================================================================
# 10. Decimal arithmetic
# ================================================================

def gen_decimal():
    a = rng.randint(10, 99999) / 100
    b = rng.randint(10, 99999) / 100

    kind = rng.choice([
        "add",
        "subtract",
        "multiply",
    ])

    if kind == "add":
        answer = round(a + b, 4)
        symbol = "+"

    elif kind == "subtract":
        a, b = max(a, b), min(a, b)
        answer = round(a - b, 4)
        symbol = "-"

    else:
        answer = round(a * b, 4)
        symbol = "*"

    sa = fmt_decimal(a)
    sb = fmt_decimal(b)
    ans = fmt_decimal(answer)

    q = f"What is {sa} {symbol} {sb}?"
    work = f"{sa} {symbol} {sb} = {ans}"

    return make(q, work, ans)


# ================================================================
# 11. Percentages
# ================================================================

def gen_percentage():
    base = 100 * rng.randint(1, 100)

    if rng.random() < 0.5:
        percent = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    else:
        percent = rng.randint(1, 99)

    kind = rng.choice([
        "find",
        "increase",
        "decrease",
    ])

    value = Fraction(base * percent, 100)

    if kind == "find":
        answer = value

        q = f"What is {percent}% of {base}?"

        work = (
            f"{percent}/100 * {base} "
            f"= {fmt_fraction(answer)}"
        )

    elif kind == "increase":
        answer = Fraction(base) + value

        q = f"Increase {base} by {percent}%."

        work = (
            f"{percent}% of {base} = {fmt_fraction(value)}; "
            f"{base} + {fmt_fraction(value)} "
            f"= {fmt_fraction(answer)}"
        )

    else:
        answer = Fraction(base) - value

        q = f"Decrease {base} by {percent}%."

        work = (
            f"{percent}% of {base} = {fmt_fraction(value)}; "
            f"{base} - {fmt_fraction(value)} "
            f"= {fmt_fraction(answer)}"
        )

    return make(q, work, fmt_fraction(answer))


# ================================================================
# 12. Factors and multiples
# ================================================================

def gen_factors():
    kind = rng.choice([
        "gcd",
        "lcm",
        "factors",
        "prime",
    ])

    if kind == "gcd":
        if rng.random() < 0.6:
            g = rng.randint(2, 20)
            a, b = g * rng.randint(1, 25), g * rng.randint(1, 25)
        else:
            a, b = rng.randint(10, 500), rng.randint(10, 500)

        answer = math.gcd(a, b)

        q = f"What is the greatest common divisor of {a} and {b}?"
        work = f"GCD({a}, {b}) = {answer}"

    elif kind == "lcm":
        a, b = rng.randint(2, 60), rng.randint(2, 60)
        answer = lcm(a, b)

        work = (
            f"LCM({a}, {b}) = "
            f"({a} * {b}) / {math.gcd(a, b)} = {answer}"
        )

        q = f"What is the least common multiple of {a} and {b}?"

    elif kind == "factors":
        n = rng.randint(2, 300)

        answer = ", ".join(str(i) for i in range(1, n + 1) if n % i == 0)

        q = f"List all positive factors of {n}."
        work = f"The positive factors of {n} are {answer}."

    else:
        want_prime = rng.random() < 0.5  # balanced yes / no

        while True:
            n = rng.randint(2, 5000)

            is_prime = all(
                n % i != 0
                for i in range(2, math.isqrt(n) + 1)
            )

            if is_prime == want_prime:
                break

        answer = "yes" if is_prime else "no"

        q = f"Is {n} a prime number? Answer yes or no."

        if is_prime:
            work = (
                f"{n} has no positive divisors "
                f"other than 1 and itself."
            )
        else:
            divisor = next(
                i for i in range(2, math.isqrt(n) + 1)
                if n % i == 0
            )

            work = (
                f"{n} = {divisor} * {n // divisor}, "
                f"so it is not prime."
            )

    return make(q, work, answer)


# ================================================================
# 13. Exponents
# ================================================================

def gen_exponents():
    kind = rng.choice([
        "power",
        "square",
        "cube",
    ])

    if kind == "power":
        base = rng.randint(2, 15)
        exponent = rng.randint(2, 8)

        while base ** exponent > 10 ** 8:
            exponent -= 1

    elif kind == "square":
        base = rng.randint(2, 300)
        exponent = 2

    else:
        base = rng.randint(2, 60)
        exponent = 3

    answer = base ** exponent

    q = rng.choice([
        f"What is {base}^{exponent}?",
        f"Compute {base}^{exponent}.",
        f"Evaluate {base}^{exponent}.",
        f"What is {base} to the power of {exponent}?",
    ])

    work = (
        f"{base}^{exponent} = "
        + " * ".join([str(base)] * exponent)
        + f" = {answer}"
    )

    return make(q, work, answer)


# ================================================================
# 14. Basic algebra
# ================================================================

def gen_algebra():
    kind = rng.choice([
        "add",
        "subtract",
        "multiply",
        "divide",
    ])

    x = rng.randint(-50, 100)
    a = rng.randint(2, 20)
    b = rng.randint(1, 100)

    if kind == "add":
        c = x + b

        q = f"Solve for x: x + {b} = {c}."
        work = f"x = {c} - {b} = {x}"
        answer = x

    elif kind == "subtract":
        c = x - b

        q = f"Solve for x: x - {b} = {c}."
        work = f"x = {c} + {b} = {x}"
        answer = x

    elif kind == "multiply":
        c = a * x

        q = f"Solve for x: {a}x = {c}."
        work = f"x = {c} / {a} = {x}"
        answer = x

    else:
        c = a * x

        q = f"Solve for x: x / {a} = {x}."
        work = f"x = {x} * {a} = {c}"
        answer = c

    return make(q, work, answer)


# ================================================================
# Generator configuration
# ================================================================

GENERATORS = [
    ("addition", gen_add, 0.10),
    ("subtraction", gen_sub, 0.08),
    ("multiplication", gen_mul, 0.08),
    ("division", gen_div, 0.07),
    ("comparison", gen_compare, 0.06),
    ("sequences", gen_sequence, 0.06),
    ("place_value", gen_place_value, 0.08),
    ("multi_step", gen_multi_step, 0.10),
    ("fractions", gen_fraction, 0.10),
    ("decimals", gen_decimal, 0.07),
    ("percentages", gen_percentage, 0.07),
    ("factors_multiples", gen_factors, 0.06),
    ("exponents", gen_exponents, 0.05),
    ("algebra", gen_algebra, 0.02),
]


# ================================================================
# Evaluation exclusion
# ================================================================

def normalize_question(q):
    return " ".join(
        str(q).strip().lower().split()
    )


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_signature(q):
    """Ordered tuple of the numbers in a question (None if fewer than 2).

    Catches the same eval problem written with a different phrasing,
    e.g. "What is 14 * 6?" vs "Compute 14 * 6.". It is only used together
    with the answer, so "14 + 6" is not dropped because "14 * 6" is held out.
    """
    nums = NUM_RE.findall(str(q))
    return tuple(nums) if len(nums) >= 2 else None


def load_excluded():
    excluded = set()
    sigs = {}  # numbers tuple -> set of eval answers (None = unknown)

    for rel in EVAL_FILES:
        path = ROOT / rel

        if not path.exists():
            print(f"WARNING: Evaluation file not found: {path}")
            continue

        loaded = 0

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    question = obj.get("question")

                    if question:
                        excluded.add(normalize_question(question))

                        sig = numbers_signature(question)
                        if sig:
                            ans = obj.get("answer")
                            ans = None if ans is None else str(ans).strip().lower()
                            sigs.setdefault(sig, set()).add(ans)

                        loaded += 1

                except (json.JSONDecodeError, TypeError, AttributeError):
                    continue

        print(
            f"Loaded {loaded:,} evaluation questions "
            f"from {rel}"
        )

    return excluded, sigs


# ================================================================
# Rendering
# ================================================================

def render(problem):
    q = problem["question"]
    work = problem["work"]
    answer = problem["answer"]

    if rng.random() < 0.75:
        return (
            f"Question: {q}\n"
            f"Work: {work}\n"
            f"Answer: {answer}"
        )

    return (
        f"Question: {q}\n"
        f"Answer: {answer}"
    )


# ================================================================
# Dataset generation
# ================================================================

def write_dataset(out_path, count, excluded, sigs, max_repeat):
    names = [name for name, _, _ in GENERATORS]
    funcs = [func for _, func, _ in GENERATORS]
    weights = [weight for _, _, weight in GENERATORS]

    counts = Counter()
    seen = Counter()  # hash(normalized question) -> times written
    skipped_exact = skipped_sig = skipped_dup = 0
    stall = 0
    samples = {}

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with out_path.open("w", encoding="utf-8") as f:

        written = 0

        while written < count:

            index = rng.choices(
                range(len(funcs)),
                weights=weights,
                k=1
            )[0]

            category = names[index]
            problem = funcs[index]()

            key = normalize_question(problem["question"])

            if key in excluded:
                skipped_exact += 1
                continue

            sig = numbers_signature(problem["question"])

            if (
                sig is not None
                and sig in sigs
                and (None in sigs[sig]
                     or str(problem["answer"]).strip().lower() in sigs[sig])
            ):
                skipped_sig += 1
                continue

            h = hash(key)

            if max_repeat and seen[h] >= max_repeat:
                skipped_dup += 1
                stall += 1

                if stall > 5_000_000:
                    print(
                        "WARNING: question space exhausted, "
                        f"stopping early at {written:,} examples"
                    )
                    break

                continue

            stall = 0
            seen[h] += 1

            text = render(problem)

            record = {
                "text": text,
                "category": category,
                "question": problem["question"],
                "answer": problem["answer"],
            }

            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            written += 1
            counts[category] += 1

            if len(samples.setdefault(category, [])) < 2:
                samples[category].append(text)

            if written % 100_000 == 0:
                print(
                    f"Generated {written:,}/{count:,} "
                    f"| skipped {skipped_exact + skipped_sig + skipped_dup:,}"
                )

    total = sum(counts.values())

    print("\n" + "=" * 65)
    print("MATH SYNTH V2 GENERATION COMPLETE")
    print("=" * 65)

    print(f"Output: {out_path}")
    print(f"Total examples: {total:,}  (requested {count:,})")
    print(f"Distinct questions: {len(seen):,}")
    print(f"Skipped, exact eval match: {skipped_exact:,}")
    print(f"Skipped, eval number-signature match: {skipped_sig:,}")
    print(f"Skipped, over repeat cap ({max_repeat}): {skipped_dup:,}")

    print("\nCategory distribution (target vs actual):")

    for (name, _, weight) in GENERATORS:
        n = counts[name]
        pct = 100 * n / max(total, 1)

        print(
            f"  {name:20s} {n:>10,} ({pct:5.2f}%)  target {100 * weight:5.2f}%"
        )

    print("\nSample examples:")

    for category in names:
        for sample in samples.get(category, []):
            print(f"\n[{category}]")
            print(sample)
            print("-" * 45)


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate expanded synthetic mathematics data."
    )

    parser.add_argument(
        "--n-examples",
        type=int,
        default=DEFAULT_N
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )

    parser.add_argument(
        "--out",
        default=DEFAULT_OUT
    )

    parser.add_argument(
        "--max-repeat",
        type=int,
        default=5,
        help="max times one identical question may appear (0 = unlimited)"
    )

    args = parser.parse_args()

    if args.n_examples < 1:
        parser.error("--n-examples must be at least 1")

    rng.seed(args.seed)

    print("EdgeLM Mathematics Synthesizer v2")
    print(f"Target examples: {args.n_examples:,}")
    print(f"Random seed: {args.seed}")
    print(f"Output: {args.out}")

    excluded, sigs = load_excluded()

    print(
        f"\nUnique evaluation questions excluded: "
        f"{len(excluded):,}"
    )

    write_dataset(
        ROOT / args.out,
        args.n_examples,
        excluded,
        sigs,
        args.max_repeat
    )


if __name__ == "__main__":
    main()
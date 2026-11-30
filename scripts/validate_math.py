import json, re, sys, math, collections
from fractions import Fraction
from decimal import Decimal

path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/math_synth_v2.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
NUM = r"-?\d+(?:\.\d+)?"
bad = collections.Counter(); ex = {}

def F(x): return Fraction(x)
def ffmt(x):
    x = Fraction(x); return str(x.numerator) if x.denominator == 1 else str(x)
def dfmt(x):
    s = f"{x:.4f}".rstrip("0").rstrip("."); return s

def expected(cat, q):
    """Independently compute the answer from the question text alone."""
    if cat == "addition":
        a, b = map(int, re.findall(r"\d+", q)); return str(a + b)
    if cat == "subtraction":
        a, b = map(int, re.findall(r"\d+", q))
        if q.startswith("Subtract"): a, b = b, a      # "Subtract b from a"
        assert a >= b; return str(a - b)
    if cat == "multiplication":
        a, b = map(int, re.findall(r"\d+", q)); return str(a * b)
    if cat == "division":
        a, b = map(int, re.findall(r"\d+", q))
        assert a % b == 0; return str(a // b)
    if cat == "comparison":
        a, b = map(int, re.findall(r"\d+", q))
        return str(max(a, b) if "larger" in q else min(a, b))
    if cat == "sequences":
        seq = list(map(int, re.findall(r"\d+", q.split(":")[1])))
        d = {seq[i + 1] - seq[i] for i in range(len(seq) - 1)}
        if len(d) == 1: return str(seq[-1] + d.pop())
        r = {Fraction(seq[i + 1], seq[i]) for i in range(len(seq) - 1)}
        assert len(r) == 1; return str(int(seq[-1] * r.pop()))
    if cat == "place_value":
        if q.startswith("What number is represented by"):
            return str(sum(map(int, re.findall(r"\d+", q))))
        if q.startswith("Write"):
            n = int(re.findall(r"\d+", q)[0]); s = str(n)
            return " + ".join(str(int(d) * 10 ** (len(s) - i - 1)) for i, d in enumerate(s) if d != "0")
        d, n = re.findall(r"digit (\d) in (\d+)", q)[0]
        assert n.count(d) == 1 and d != "0"
        return str(int(d) * 10 ** (len(n) - n.index(d) - 1))
    if cat == "multi_step":
        e = q[len("Calculate "):-1]
        return str(int(eval(e, {"__builtins__": {}})))   # Python precedence == school precedence here
    if cat == "fractions":
        if q.startswith("Find a fraction equivalent"):
            a, b, d = map(int, re.findall(r"\d+", q))
            return None   # handled separately
        if q.startswith("Which fraction"):
            m = re.match(r"Which fraction is larger, (\S+) or (\S+)\?", q)
            x, y = F(m.group(1)), F(m.group(2)); return ffmt(max(x, y))
        m = re.match(r"What is (.+?) ([+\-*/]) (.+?)\?$", q)
        # operands may be bracketed fractions
        L, op, R = m.group(1).strip("()"), m.group(2), m.group(3).strip("()")
        x, y = F(L), F(R)
        return ffmt({"+": x + y, "-": x - y, "*": x * y, "/": x / y}[op])
    if cat == "decimals":
        m = re.match(rf"What is ({NUM}) ([+\-*]) ({NUM})\?", q)
        x, y = Decimal(m.group(1)), Decimal(m.group(2 + 1))
        r = {"+": x + y, "-": x - y, "*": x * y}[m.group(2)]
        return dfmt(r)
    if cat == "percentages":
        if q.startswith("What is"):
            p, b = map(int, re.findall(r"\d+", q)); return ffmt(Fraction(p * b, 100))
        b, p = map(int, re.findall(r"\d+", q))
        v = Fraction(p * b, 100)
        return ffmt(b + v if q.startswith("Increase") else b - v)
    if cat == "factors_multiples":
        n = list(map(int, re.findall(r"\d+", q)))
        if "greatest common divisor" in q: return str(math.gcd(*n))
        if "least common multiple" in q: return str(n[0] * n[1] // math.gcd(*n))
        if q.startswith("List all"):
            return ", ".join(str(i) for i in range(1, n[0] + 1) if n[0] % i == 0)
        v = n[0]; return "yes" if v > 1 and all(v % i for i in range(2, int(v ** 0.5) + 1)) else "no"
    if cat == "exponents":
        b, e = map(int, re.findall(r"\d+", q)); return str(b ** e)
    if cat == "algebra":
        m = re.match(r"Solve for x: (.+)\.$", q); eq = m.group(1)
        lhs, rhs = eq.split(" = "); rhs = Fraction(rhs)
        def f(x):
            l = lhs.replace("x", f"({x})")
            l = re.sub(r"(\d)\(", r"\1*(", l)
            return Fraction(eval(re.sub(r"(\d+)", r"Fraction(\1)", l), {"Fraction": Fraction}))
        f0, f1 = f(0), f(1); slope = f1 - f0
        assert slope != 0
        sol = (rhs - f0) / slope
        assert sol.denominator == 1
        return str(sol.numerator)
    raise ValueError(cat)

# ----- Work-line consistency: every pure-arithmetic piece in a chain must agree -----
def val(expr):
    e = expr.replace("^", "**")
    e = re.sub(rf"({NUM})", r"Fraction('\1')", e)
    return eval(e, {"Fraction": Fraction, "__builtins__": {}})

def check_work(work, answer):
    for clause in re.split(r";\s+|\.\s+", work):
        parts = [p.strip() for p in clause.split(" = ")]
        vals = []
        for p in parts:
            if re.fullmatch(r"[\d\s+\-*/().^]+", p) or re.fullmatch(r"-?\d+(?:\.\d+)?", p):
                try: vals.append(val(p))
                except Exception: return False
        if len(set(vals)) > 1: return False
    return True

for r in rows:
    cat, q, a, t = r["category"], r["question"], r["answer"], r["text"]
    try:
        # answer line in text must equal the answer field
        if not t.endswith(f"Answer: {a}"): raise AssertionError("text/answer mismatch")
        if q.startswith("Find a fraction equivalent"):
            x, y, d = map(int, re.findall(r"\d+", q)); c, d2 = map(int, a.split("/"))
            ok = d2 == d and Fraction(c, d2) == Fraction(x, y)
        else:
            ok = expected(cat, q) == a
        if not ok: raise AssertionError("wrong answer")
        wm = re.search(r"\nWork: (.*)\nAnswer:", t)
        if wm and not check_work(wm.group(1), a): raise AssertionError("inconsistent work")
    except Exception as e:
        bad[(cat, str(e)[:30])] += 1; ex.setdefault((cat, str(e)[:30]), t)

print("rows checked:", len(rows)); print("PROBLEMS:", dict(bad))
for k, v in ex.items(): print("\n", k, "\n", v)
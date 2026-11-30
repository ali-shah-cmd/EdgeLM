import json, re, sys, collections
path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/word_problems_v2.jsonl"
rows = [json.loads(l, ) for l in open(path, encoding="utf-8")]
bad = collections.Counter(); ex = {}

def expected(cat, q):
    n = list(map(int, re.findall(r"\d+", q)))
    if cat == "word_add":  assert len(n) == 2; return n[0] + n[1]
    if cat == "word_sub":  assert len(n) == 2 and n[0] >= n[1]; return n[0] - n[1]
    if cat == "word_mul":  assert len(n) == 2; return n[0] * n[1]
    if cat == "word_div":
        assert len(n) == 2; hi, lo = max(n), min(n)
        assert hi % lo == 0 and hi != lo; return hi // lo     # total is the larger number
    if cat == "word_two_step":
        assert len(n) == 3
        if "packs of" in q:          return n[0] * n[1] - n[2]
        if "and then loses" in q:    return n[0] + n[1] - n[2]
        if "starts the day" in q:    return n[0] - n[1] + n[2]
        if "bundles" in q:           return n[0] * n[1] + n[2]
        raise AssertionError("unknown two-step form")
    raise AssertionError(cat)

def check_work(work, answer):
    last = None
    for clause in work.split("; "):
        m = re.fullmatch(r"(\d+) ([+\-*/]) (\d+) = (-?\d+)", clause)
        if not m: return False
        a, op, b, r = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        v = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[op]
        if v != r: return False
        last = r
    return last == int(answer)

for r in rows:
    cat, q, a, t = r["category"], r["question"], r["answer"], r["text"]
    try:
        if not t.endswith(f"Answer: {a}"): raise AssertionError("text/answer mismatch")
        if int(a) != expected(cat, q): raise AssertionError("wrong answer")
        if int(a) < 0: raise AssertionError("negative answer")
        wm = re.search(r"\nWork: (.*)\nAnswer:", t)
        if not check_work(wm.group(1), a): raise AssertionError("bad work")
        if re.search(r"(?<![\d.])1 (?:more )?(?!was\b|were\b)[a-z]+s\b", q) and not re.search(r"1 (?:was|were)\b", q):
            pass
    except Exception as e:
        bad[(cat, str(e)[:30])] += 1; ex.setdefault((cat, str(e)[:30]), t)
print("rows checked:", len(rows)); print("PROBLEMS:", dict(bad))
for k, v in ex.items(): print("\n", k, "\n", v)
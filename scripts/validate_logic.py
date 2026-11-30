import json, re, sys, itertools, collections
sys.path.insert(0, "scripts")  # run from C:\\Work\\SLM
import make_word_logic_v2 as w

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "data/raw/logic_synth_v2.jsonl", encoding="utf-8")]
YN_RE = re.compile(r"\s*(" + "|".join(re.escape(y) for y in w.YN) + r")$")
CONC_RE = [re.compile("^" + re.escape(c).replace(re.escape("{s}"), "(.+)") + "$") for c in w.CONCLUDE]

def strip_yn(q):
    m = YN_RE.search(q); assert m, q
    return q[:m.start()]

def sentences(q):
    return re.split(r"(?<=[.?]) ", q)

def conclusion(sent):
    for r in CONC_RE:
        m = r.match(sent)
        if m: return m.group(1)
    return None

# ---------- literal map for conditional tables ----------
lit = {}
def add(text, key, sign):
    for t in {text, text[0].upper() + text[1:]}:
        if t in lit: assert lit[t] == (key, sign), (t, lit[t], (key, sign))
        lit[t] = (key, sign)
for table, mapping in ((w.COND, [(0, 1, 1, True), (1, 0, 1, False), (2, 2, 1, True), (3, 2, 1, False)]),):
    pass
for name in w.NAMES + ["X"]:
    for P, nP, Q, nQ in w.COND:
        P, nP, Q, nQ = [t.format(n=name) for t in (P, nP, Q, nQ)]
        add(P, P, True); add(nP, P, False); add(Q, Q, True); add(nQ, Q, False)
    for A, B, C, nA, nC in w.CHAINS:
        A, B, C, nA, nC = [t.format(n=name) for t in (A, B, C, nA, nC)]
        add(A, A, True); add(nA, A, False); add(B, B, True); add(C, C, True); add(nC, C, False)
    for A, B, nA, nB in w.DISJ:
        A, B, nA, nB = [t.format(n=name) for t in (A, B, nA, nB)]
        add(A, A, True); add(nA, A, False); add(B, B, True); add(nB, B, False)

def entail(models_vars, constraints, query):
    """constraints: list of fn(assign)->bool ; query: fn(assign)->bool. returns (entails_q, entails_notq)"""
    keys = sorted(models_vars)
    e_q = e_nq = True; any_model = False
    for vals in itertools.product([False, True], repeat=len(keys)):
        a = dict(zip(keys, vals))
        if all(c(a) for c in constraints):
            any_model = True
            r = query(a)
            if not r: e_q = False
            if r: e_nq = False
    assert any_model, "inconsistent premises"
    return e_q, e_nq

def check_label(e_q, e_nq, plain, label):
    if plain:   # "Is X a Y?" : yes needs entailed, no needs entailed-negation
        return (label == "yes" and e_q) or (label == "no" and e_nq)
    return (label == "yes") == e_q   # "Can we conclude": yes iff entailed

bad = collections.Counter(); seen = collections.Counter()
bad_examples = {}

def fail(kind, row):
    bad[kind] += 1; bad_examples.setdefault(kind, row["text"])

# ---------- ordering ----------
LESS = {"shorter": "tall", "younger": "age", "slower": "speed", "lighter": "weight"}
GREAT = {"taller", "older", "faster", "heavier"}
SUP_G = {"tallest", "oldest", "fastest", "heaviest"}; SUP_L = {"shortest", "youngest", "slowest", "lightest"}

def check_order(row):
    q = row["question"]
    stm = re.findall(r"(\w+) is (shorter|younger|slower|lighter|taller|older|faster|heavier) than (\w+)", q)
    edges = set()
    for a, rel, b in stm:
        edges.add((a, b) if rel in LESS else (b, a))   # (lower, higher)
    people = {x for e in edges for x in e}
    # unique total order check
    order = []
    remaining = set(people)
    while remaining:
        mins = [p for p in remaining if not any((o, p) in edges and o in remaining for o in remaining)]
        if len(mins) != 1: return False
        order.append(mins[0]); remaining.remove(mins[0])
    n = len(order)
    qq = q.split(". ")[-1]
    if m := re.match(r"Who is the second (\w+)\?", qq):
        exp = order[-2] if m.group(1) in SUP_G else order[1]
        assert m.group(1) in SUP_G | SUP_L
    elif m := re.match(r"Who is the (\w+)\?", qq):
        exp = order[-1] if m.group(1) in SUP_G else order[0]
        assert m.group(1) in SUP_G | SUP_L
    elif qq.startswith("Who is in the middle by"):
        if n % 2 == 0: return False
        exp = order[n // 2]
    else:
        return False
    return exp == row["answer"]

# ---------- conditional / disjunction ----------
def check_prop(row):
    q = strip_yn(row["question"]); sents = sentences(q)
    concl = conclusion(sents[-1]); assert concl, sents[-1]
    cl = lit[concl]
    cons = []; vs = set()
    body = sents[:-1]
    if body[0].startswith("At least one of these is true: "):
        m = re.match(r"At least one of these is true: (.+), or (.+)\.$", body[0])
        a, b = lit[m.group(1)], lit[m.group(2)]
        vs |= {a[0], b[0]}
        cons.append(lambda x, a=a, b=b: x[a[0]] == a[1] or x[b[0]] == b[1])
        rest = body[1:]
    else:
        rest = body
        while rest and rest[0].startswith("If "):
            m = re.match(r"If (.+), then (.+)\.$", rest[0]); a, b = lit[m.group(1)], lit[m.group(2)]
            assert a[1] and b[1]
            vs |= {a[0], b[0]}
            cons.append(lambda x, a=a, b=b: (x[a[0]] != a[1]) or (x[b[0]] == b[1]))
            rest = rest[1:]
    for s_ in rest:
        l = lit[s_[:-1]]; vs.add(l[0]); cons.append(lambda x, l=l: x[l[0]] == l[1])
    vs.add(cl[0])
    e_q, e_nq = entail(vs, cons, lambda x: x[cl[0]] == cl[1])
    return check_label(e_q, e_nq, False, row["answer"])

# ---------- deduction ----------
PLURAL2SING = dict(w.ANIMAL_SINGULAR)
for p_, s_ in w.GENERAL_PARENTS + list(w.CLASS_PARENTS.values()): PLURAL2SING[p_] = s_

def check_ded(row):
    q = strip_yn(row["question"]); sents = sentences(q)
    first = sents[0]
    m = (re.match(r"^(?:Every|Each) member of the (\w+) group has (.+)\.$", first)
         or re.match(r"^Everyone in the (\w+) group has (.+)\.$", first))
    if m:   # group / property family
        g, p = m.group(1), m.group(2)
        cons = [lambda x: (not x["M"]) or x["H"]]
        n = sents[1].split(" ")[0]
        s2 = sents[1]
        if s2 in (f"{n} is a member of the {g} group.", f"{n} belongs to the {g} group."): cons.append(lambda x: x["M"])
        elif s2 == f"{n} has {p}.": cons.append(lambda x: x["H"])
        elif s2 == f"{n} does not have {p}.": cons.append(lambda x: not x["H"])
        else: return False
        last = sents[2]
        if last == f"Does {n} have {p}?": plain, qf = True, (lambda x: x["H"])
        else:
            c = conclusion(last)
            if c == f"{n} is a member of the {g} group": qf = lambda x: x["M"]
            elif c == f"{n} is not a member of the {g} group": qf = lambda x: not x["M"]
            else: return False
            plain = False
        e_q, e_nq = entail({"M", "H"}, cons, qf)
        return check_label(e_q, e_nq, plain, row["answer"])
    # animal family
    cons = []; vs = set(); facts = []
    for s_ in sents[:-1]:
        if m := re.match(r"^All (.+) are (.+)\.$", s_):
            x, y = PLURAL2SING[m.group(1)], PLURAL2SING[m.group(2)]; vs |= {x, y}
            cons.append(lambda a, x=x, y=y: (not a[x]) or a[y])
        elif m := re.match(r"^No (.+) are (.+)\.$", s_):
            x, y = PLURAL2SING[m.group(1)], PLURAL2SING[m.group(2)]; vs |= {x, y}
            cons.append(lambda a, x=x, y=y: (not a[x]) or (not a[y]))
        elif m := re.match(r"^(\w+) is (?:a|an) (.+)\.$", s_):
            x = m.group(2); vs.add(x); cons.append(lambda a, x=x: a[x])
        else: return False
    last = sents[-1]
    if m := re.match(r"^Is (\w+) (?:a|an) (.+)\?$", last): plain, y = True, m.group(2)
    else:
        c = conclusion(last)
        if not c: return False
        m = re.match(r"^(\w+) is (?:a|an) (.+)$", c)
        plain, y = False, m.group(2)
    vs.add(y)
    e_q, e_nq = entail(vs, cons, lambda a: a[y])
    return check_label(e_q, e_nq, plain, row["answer"])

for r in rows:
    seen[r["category"]] += 1
    try:
        if r["category"] == "logic_order": ok = check_order(r)
        elif r["category"] in ("logic_conditional", "logic_disjunction"): ok = check_prop(r)
        else: ok = check_ded(r)
    except Exception as e:
        ok = False; bad_examples.setdefault("EXC " + repr(e)[:80], r["text"])
    if not ok: fail(r["category"], r)

print("rows checked:", dict(seen)); print("WRONG:", dict(bad))
for k, v in bad_examples.items(): print("\n", k, "\n", v)
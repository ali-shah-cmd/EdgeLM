import json
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
STRIDE = 20          # every 20th record -> about 5,700 records from the whole file
LIMIT = 2048

def n_tok(text):
    return len(tok.encode(text).ids)

stats = {}           # domain -> list of (think_len, full_len, short_len)
examples = {}        # domain -> one sample question, to see what the domain is

with open("data/raw/openthoughts_114k.jsonl", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % STRIDE != 0:
            continue
        msgs = json.loads(line)["messages"]
        q = next(m["content"] for m in msgs if m["role"] == "user")
        a = next(m["content"] for m in msgs if m["role"] == "assistant")
        think, sol = a.split("</think>", 1) if "</think>" in a else ("", a)

        if q.startswith("Generate an executable Python function"):
            dom = "code"
        elif "\\boxed" in q:
            dom = "math"
        else:
            dom = "other"

        nq = n_tok("User: " + q + "\nAssistant:")
        nt, ns = n_tok(think), n_tok(sol)
        stats.setdefault(dom, []).append((nt, 1 + nq + nt + ns + 1, 1 + nq + ns + 1))
        examples.setdefault(dom, q[:200])

print(f"{'domain':8s} {'count':>6s} {'think med':>10s} {'full fits':>10s} {'sol-only fits':>14s}")
for dom, rows in stats.items():
    arr = np.array(rows)
    print(f"{dom:8s} {len(arr):6d} {int(np.median(arr[:, 0])):10d} "
          f"{100 * (arr[:, 1] <= LIMIT).mean():9.1f}% {100 * (arr[:, 2] <= LIMIT).mean():13.1f}%")

print()
for dom, q in examples.items():
    print(dom, "->", repr(q))
import json
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
N = 5000                      # sample size
LIMIT = 2048

def n_tok(text):
    return len(tok.encode(text).ids)

q_len, think_len, sol_len, full_len, short_len = [], [], [], [], []
is_code = []
with open("data/raw/openthoughts_114k.jsonl", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= N:
            break
        msgs = json.loads(line)["messages"]
        q = next(m["content"] for m in msgs if m["role"] == "user")
        a = next(m["content"] for m in msgs if m["role"] == "assistant")
        if "</think>" in a:
            think, sol = a.split("</think>", 1)
        else:
            think, sol = "", a

        nq = n_tok("User: " + q + "\nAssistant:")
        nt = n_tok(think)
        ns = n_tok(sol)
        q_len.append(nq); think_len.append(nt); sol_len.append(ns)
        full_len.append(1 + nq + nt + ns + 1)      # <eos> + question + think + solution + <eos>
        short_len.append(1 + nq + ns + 1)          # same, without the thinking
        is_code.append(q.startswith("Generate an executable Python function"))

def p(name, arr):
    arr = np.array(arr)
    print(f"{name:10s} median {int(np.median(arr)):6d}   p90 {int(np.percentile(arr, 90)):6d}")

p("question", q_len); p("think", think_len); p("solution", sol_len)
full = np.array(full_len); short = np.array(short_len); code = np.array(is_code)
print()
print("code problems: %.1f%%" % (100 * code.mean()))
print("full example fits 2048:        %.1f%%" % (100 * (full <= LIMIT).mean()))
print("solution-only fits 2048:       %.1f%%" % (100 * (short <= LIMIT).mean()))
print("solution-only fits, non-code:  %.1f%%" % (100 * ((short <= LIMIT) & ~code).mean()))
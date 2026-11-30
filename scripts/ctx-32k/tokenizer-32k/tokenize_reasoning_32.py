"""
tokenize_reasoning32k.py - tokenize data/raw/reasoning_synth.jsonl with the NEW 32k tokenizer.

The old reasoning_synth.bin was made with the 16k tokenizer, so its ids are useless for the 32k model.
Every 200th example is held out for validation (so every category is represented).

    python scripts\\tokenize_reasoning32k.py
"""

import argparse
import json
import os
from itertools import islice

import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--src", default="data/raw/reasoning_synth.jsonl")
p.add_argument("--tokenizer", default="tokenizer_32k/tokenizer.json")
p.add_argument("--train_out", default="data/tokenized/reasoning_train32k.bin")
p.add_argument("--val_out", default="data/tokenized/reasoning_val32k.bin")
p.add_argument("--val_every", type=int, default=200)
args = p.parse_args()

tok = Tokenizer.from_file(args.tokenizer)
EOS = tok.token_to_id("<eos>")
os.makedirs(os.path.dirname(args.train_out), exist_ok=True)


def read_docs(path):
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            if "text" not in row:
                raise SystemExit(f"line {line_no} has no 'text' field, keys are: {list(row)}")
            yield row["text"]


docs = read_docs(args.src)
doc_id = n_train = n_val = 0

with open(args.train_out, "wb") as f_train, open(args.val_out, "wb") as f_val:
    while True:
        batch = list(islice(docs, 5000))
        if not batch:
            break
        for enc in tok.encode_batch(batch):
            arr = np.array(enc.ids + [EOS], dtype=np.uint16)     # <eos> AFTER each example, like train data
            if doc_id % args.val_every == 0:
                arr.tofile(f_val)
                n_val += len(arr)
            else:
                arr.tofile(f_train)
                n_train += len(arr)
            doc_id += 1
        if doc_id % 100_000 < 5000:
            print(f"{doc_id:,} examples processed", flush=True)

print(f"examples: {doc_id:,}")
print(f"train tokens: {n_train:,}  ({n_train / max(1, doc_id - doc_id // args.val_every):.1f} per example)")
print(f"val tokens  : {n_val:,}")

data = np.memmap(args.train_out, dtype=np.uint16, mode="r")
print("max token id:", int(data.max()), "(must be below", tok.get_vocab_size(), ")")
print("--- first 80 tokens decoded ---")
print(tok.decode(data[:80].tolist(), skip_special_tokens=False))
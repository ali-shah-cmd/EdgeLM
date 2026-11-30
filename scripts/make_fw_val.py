import argparse
import os

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
p.add_argument("--out", default="data/tokenized16k/fw_val.bin")
p.add_argument("--tokens", type=int, default=2_000_000)
p.add_argument("--dump", default="CC-MAIN-2024-10")
args = p.parse_args()

if os.path.exists(args.out):
    raise SystemExit(f"{args.out} already exists, not overwriting.")

tok = Tokenizer.from_file(args.tokenizer)
EOS = tok.token_to_id("<eos>")
assert tok.get_vocab_size() <= 16384, "this must be the 16k tokenizer"

ds = load_dataset("HuggingFaceFW/fineweb-edu", name=args.dump,
                  split="train", streaming=True)

parts, total, batch = [], 0, []
for row in ds:
    batch.append(row["text"][:100_000])
    if len(batch) == 500:
        for enc in tok.encode_batch(batch):
            ids = enc.ids + [EOS]
            parts.append(np.array(ids, dtype=np.uint16))
            total += len(ids)
        batch = []
        print(f"{total:,} tokens", flush=True)
        if total >= args.tokens:
            break

arr = np.concatenate(parts)
assert int(arr.max()) < 16384
os.makedirs(os.path.dirname(args.out), exist_ok=True)
arr.tofile(args.out)
print(f"wrote {len(arr):,} tokens to {args.out}")
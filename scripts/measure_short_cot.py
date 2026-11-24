import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
LIMIT = 2048
SAMPLE = 3000          # about 3000 examples per dataset is enough for the statistics

# (name, hugging face repo, config, question field, answer field)
SOURCES = [
    ("gsm8k",     "openai/gsm8k",                          "main", "question", "answer"),
    ("metamath",  "meta-math/MetaMathQA",                  None,   "query",    "response"),
    ("orca-math", "microsoft/orca-math-word-problems-200k", None,  "question", "answer"),
]

for name, repo, config, qf, af in SOURCES:
    try:
        ds = load_dataset(repo, config, split="train")
    except Exception as e:
        print(f"{name}: could not load ({e})")
        continue

    total = len(ds)
    step = max(1, total // SAMPLE)
    ds = ds.select(range(0, total, step))      # spread the sample over the whole dataset

    lens = []
    for r in ds:
        text = "User: " + r[qf] + "\nAssistant: " + r[af]
        lens.append(1 + len(tok.encode(text).ids) + 1)      # <eos> + text + <eos>
    lens = np.array(lens)

    print(f"{name:10s} total {total:7d}  median {int(np.median(lens)):5d}  "
          f"p90 {int(np.percentile(lens, 90)):5d}  fits {LIMIT}: {100 * (lens <= LIMIT).mean():.1f}%")
    print("   sample answer:", repr(str(ds[0][af])[:200]))
from collections import Counter

from datasets import load_dataset
from huggingface_hub import list_repo_files

REPO = "EleutherAI/SmolLM2-135M-100B"
files = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
               if f.endswith(".parquet"))
fname = files[0]

ds = load_dataset("parquet", data_files=f"hf://datasets/{REPO}/{fname}",
                  split="train", streaming=True)

docs, chars = Counter(), Counter()
for i, row in enumerate(ds):
    if i == 0:
        print("columns:", list(row.keys()))
    src = row.get("source", "NO source COLUMN")
    docs[src] += 1
    chars[src] += min(len(row["text"]), 100_000)
    if i >= 20_000:
        break

n_docs, n_chars = sum(docs.values()), sum(chars.values())
for src, c in docs.most_common():
    print(f"{src}: {c / n_docs:.1%} of documents, {chars[src] / n_chars:.1%} of characters")
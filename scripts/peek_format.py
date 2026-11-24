import json

FILES = [
    "data/raw/reasoning_synth.jsonl",
    "eval_data/reasoning_eval.jsonl",
]

for path in FILES:
    print("=" * 60)
    print(path)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            print(f"--- record {i} ---")
            print(line[:600].rstrip())
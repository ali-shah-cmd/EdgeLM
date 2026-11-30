"""
make_synth_probe.py  --  build a small eval file from the SYNTH reasoning data itself.

Why: eval_data/reasoning_eval.jsonl uses wording that never appears in reasoning_synth.jsonl,
so it measures generalisation to new wording. This probe uses the training wording, so
comparing the two tells us whether a checkpoint lost the SKILL or only the ability to GENERALISE.

The output has the same fields as reasoning_eval.jsonl (category, subcategory, question,
answer, prompt) and the prompts follow the training text ("Question: ...\nWork:", or "a op b =" for bare equations), so it can be
passed straight to src\\eval_reasoning.py with --data.

Usage (from C:\\Work\\SLM):
    python scripts\\make_synth_probe.py --per-category 30
    python src\\eval_reasoning.py --ckpt checkpoints\\reasoning_cont_best_weights.pt --data eval_data/synth_probe.jsonl --device cuda --output eval_results\\probe_init.json
    python src\\eval_reasoning.py --ckpt checkpoints\\smolcont_latest.pt             --data eval_data/synth_probe.jsonl --device cuda --output eval_results\\probe_final.json
    python src\\diag_reasoning_fail.py --init eval_results\\probe_init.json --final eval_results\\probe_final.json
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Used when a row has no "question"/"answer" fields and only the "text" field:
# "Question: ...\nWork: ...\nAnswer: ..." (the Work part is optional).
TEXT_RE = re.compile(r"Question:\s*(.*?)\n(?:Work:.*?\n)?Answer:\s*(.*)\Z", re.S)


# A row that is just an equation, e.g. "61 + 50 = 111" (no Question/Work/Answer lines).
BARE_RE = re.compile(r"\s*(-?\d+\s*[+\-*]\s*-?\d+)\s*=\s*(-?\d+)\s*\Z")


def get_fields(row):
    """Return (category, question, answer, prompt) for a row, or None if it cannot be read."""
    q, a = row.get("question"), row.get("answer")
    if q is None or a is None:
        text = str(row.get("text", ""))
        m = TEXT_RE.match(text)
        if m:
            q, a = m.group(1).strip(), m.group(2).strip()
        else:
            b = BARE_RE.match(text)
            if not b:
                return None
            expr, result = b.group(1).strip(), b.group(2)
            return "bare_equation", expr, result, f"{expr} ="   # the model must continue after "="
    return row.get("category") or "no_category", str(q), str(a), f"Question: {q}\nWork:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/reasoning_synth.jsonl")
    ap.add_argument("--out", default="eval_data/synth_probe.jsonl")
    ap.add_argument("--per-category", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    k = args.per_category
    kept = {}   # category -> list of (question, answer) pairs (the reservoir)
    seen = {}   # category -> how many rows of that category we have read so far
    skipped = 0
    odd_keys = Counter()   # which key sets the rows without a "category" field have

    # Reservoir sampling: read the huge file one line at a time and keep a uniform random
    # sample of k rows per category, without loading millions of rows into memory.
    with (ROOT / args.src).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "category" not in row:
                odd_keys[tuple(sorted(row.keys()))] += 1
            fields = get_fields(row)
            if fields is None:      # a row we cannot read: count it and move on
                skipped += 1
                if skipped <= 5:    # show a few so we can see what format they have
                    print("UNREADABLE ROW:", repr(row)[:400])
                continue
            cat, question, answer, prompt = fields
            n = seen.get(cat, 0) + 1
            seen[cat] = n
            bucket = kept.setdefault(cat, [])
            if len(bucket) < k:
                bucket.append((question, answer, prompt))
            else:
                j = rng.randint(0, n - 1)      # replace an old pick with probability k / n
                if j < k:
                    bucket[j] = (question, answer, prompt)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for cat in sorted(kept):
            for question, answer, prompt in kept[cat]:
                item = {
                    "category": cat,
                    "subcategory": cat,
                    "question": question,
                    "answer": answer,
                    "prompt": prompt,
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                total += 1

    print("rows read per category:", seen)
    print("rows skipped (unreadable):", skipped)
    if odd_keys:
        print("rows WITHOUT a 'category' field, by key set:", dict(odd_keys))
    print(f"wrote {total} probe questions to {out_path}")


if __name__ == "__main__":
    main()
"""
diag_reasoning_fail.py  --  WHY did the reasoning score change between two checkpoints?

Reads the per-question results written by src\\eval_reasoning.py (one JSON object per
line, last line = run summary) for two checkpoints, and sorts every WRONG answer into a type:

  work_wrong          the model wrote "a op b = c" in its Work and the arithmetic is false  -> ARITHMETIC
  copy_error          Work is right but the Answer line differs from it                      -> COPY
  wrong_setup         Work is right, Answer matches it, still not the gold answer            -> wrong operation / misreading
  no_answer_line      Work was written but "Answer:" never came (cut off or stopped early)   -> FORMAT / length
  non_numeric_output  a number was expected, the model produced no number                    -> FORMAT
  non_yesno_output    yes/no was expected, the model produced neither                        -> FORMAT
  wrong_direct        plain wrong answer with no Work shown (prompt ended with "Answer:")    -> guess / no computation

It also counts "ran_on": the model kept going and started a new "Question:".

Usage (from C:\\Work\\SLM, venv active):
    python src\\diag_reasoning_fail.py --init eval_results\\reasoning_initial.json --final eval_results\\smolfinal_latest.json
"""
import argparse
import json
import re
from collections import Counter, defaultdict

# Matches equations such as "224 + 216 = 440" (the multiplication sign may be * or x).
EQ_RE = re.compile(r"(-?\d+)\s*([+\-*\u00d7x])\s*(-?\d+)\s*=\s*(-?\d+)")
ANSWER_RE = re.compile(r"(?im)^\s*Answer\s*:")
TYPE_ORDER = ["correct", "work_wrong", "copy_error", "wrong_setup", "no_answer_line",
              "non_numeric_output", "non_yesno_output", "wrong_direct"]


def load_records(path):
    """Read one JSON object per line and drop the final summary line."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "summary":   # the last line holds run totals, not a question
                continue
            records.append(rec)
    return records


def read_settings(path):
    """Return the 'settings' dict from the summary line (so we can see --arith-work etc.)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("type") == "summary":
                    return rec.get("settings", {})
    return {}


def norm(s):
    return re.sub(r"[^a-z0-9-]", "", str(s).lower())


def apply_op(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    return a * b


def classify(rec):
    """Return (failure_type, ran_on) for one record. 'correct' means the eval's own flag was True."""
    gen = str(rec.get("generated", ""))
    pred = str(rec.get("predicted", ""))
    gold = str(rec.get("expected", ""))
    ran_on = re.search(r"\n\s*Question\s*:", gen) is not None
    if rec.get("correct"):
        return "correct", ran_on

    has_marker = ANSWER_RE.search(gen) is not None
    work_part = ANSWER_RE.split(gen)[0] if has_marker else gen
    eqs = EQ_RE.findall(work_part)
    if eqs:
        a, op, b, c = eqs[-1]                          # last equation in the Work section
        if apply_op(int(a), op, int(b)) != int(c):
            return "work_wrong", ran_on
        if not has_marker:
            return "no_answer_line", ran_on
        if norm(pred) != norm(c):
            return "copy_error", ran_on
        return "wrong_setup", ran_on

    if re.fullmatch(r"-?\d+", gold.strip()) and not re.search(r"\d", pred):
        return "non_numeric_output", ran_on
    if gold.strip().lower() in ("yes", "no") and norm(pred) not in ("yes", "no"):
        return "non_yesno_output", ran_on
    return "wrong_direct", ran_on


def summarise(name, recs, settings):
    n = len(recs)
    results = [classify(r) for r in recs]
    types = Counter(t for t, _ in results)
    ran_on = sum(r for _, r in results)
    print(f"\n=== {name}  ({n} questions) ===")
    if settings:
        print(f"  settings: prefix={settings.get('prefix')}, arith_work={settings.get('arith_work')}, "
              f"max_new_tokens={settings.get('max_new_tokens')}, ckpt={settings.get('ckpt')}")
    print(f"  correct: {types['correct']}  ({100 * types['correct'] / n:.1f}%)")
    for t in TYPE_ORDER[1:]:
        if types[t]:
            print(f"    {t:<20} {types[t]:>4}  ({100 * types[t] / n:.1f}%)")
    print(f"  ran_on (started a new 'Question:'): {ran_on}")
    by = defaultdict(lambda: [0, 0])
    for r, (t, _) in zip(recs, results):
        key = f"{r.get('category')}/{r.get('subcategory')}"
        by[key][1] += 1
        by[key][0] += t == "correct"
    print("  accuracy per subcategory:")
    for k, (c, tot) in sorted(by.items()):
        print(f"    {k:<34} {c:>3}/{tot:<3} = {100 * c / tot:5.1f}%")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--show", type=int, default=6, help="how many regressions to print")
    args = ap.parse_args()

    init_recs, final_recs = load_records(args.init), load_records(args.final)
    init_res = summarise("INIT", init_recs, read_settings(args.init))
    final_res = summarise("FINAL", final_recs, read_settings(args.final))

    ic, fc = Counter(t for t, _ in init_res), Counter(t for t, _ in final_res)
    print("\nSide by side (count of questions):")
    print(f"  {'type':<20}{'INIT':>6}{'FINAL':>7}")
    for t in TYPE_ORDER:
        print(f"  {t:<20}{ic[t]:>6}{fc[t]:>7}")

    init_by_q = {r["question"]: t for r, (t, _) in zip(init_recs, init_res)}
    reg = [(r, t) for r, (t, _) in zip(final_recs, final_res)
           if init_by_q.get(r["question"]) == "correct" and t != "correct"]
    gains = sum(1 for r, (t, _) in zip(final_recs, final_res)
                if t == "correct" and init_by_q.get(r["question"], "correct") != "correct")
    print(f"\nRegressions (init right, final wrong): {len(reg)}    Gains (init wrong, final right): {gains}")
    print("Failure types of the regressions:", dict(Counter(t for _, t in reg)))
    for r, t in reg[:args.show]:
        print(f"\n--- {t} | {r.get('category')}/{r.get('subcategory')}")
        print("Q        :", str(r["question"])[:200].replace("\n", " "))
        print("expected :", r["expected"])
        print("generated:", repr(str(r["generated"])[:260]))


if __name__ == "__main__":
    main()
"""
qa_test.py - run one fixed question bank through your model and SmolLM / SmolLM2.

Examples (from C:\\Work\\SLM, venv active):
  python src\\qa_test.py --max_seq 8192 --rope_theta 85000 --fewshot
  python src\\qa_test.py --max_seq 8192 --rope_theta 85000            # zero-shot
  python src\\qa_test.py --models mine --label ctx8k --category arithmetic
  python src\\qa_test.py --models mine --ckpt checkpoints\\other.pt --label other
"""
import argparse, json, os, re, sys, time

import torch

# --------------------------------------------------------------------------
# 1. THE QUESTION BANK
#    fmt "qa"  -> wrapped as "Question: ...\nAnswer:"  (your training format)
#    fmt "raw" -> sent as-is, model just continues the text (normal generation)
#    answers   -> acceptable answers; empty list = free generation, not scored
# --------------------------------------------------------------------------
BANK = [
    # ---- arithmetic (your training format) ----
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 98 * 22?", "answers": ["2156"]},
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 345 + 678?", "answers": ["1023"]},
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 1000 - 357?", "answers": ["643"]},
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 12 * 12?", "answers": ["144"]},
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 56 / 7?", "answers": ["8"]},
    {"cat": "arithmetic", "fmt": "qa", "q": "What is 17 + 25?", "answers": ["42"]},
    # ---- word problems ----
    {"cat": "word", "fmt": "qa", "q": "Tom has 5 apples and buys 7 more. How many apples does Tom have now?", "answers": ["12"]},
    {"cat": "word", "fmt": "qa", "q": "A shirt costs 20 dollars and a hat costs 15 dollars. How much do both cost together?", "answers": ["35"]},
    {"cat": "word", "fmt": "qa", "q": "Sara has 18 candies and gives 5 to a friend. How many candies are left?", "answers": ["13"]},
    {"cat": "word", "fmt": "qa", "q": "A train travels 60 miles each hour for 3 hours. How far does it travel?", "answers": ["180"]},
    # ---- logic ----
    {"cat": "logic", "fmt": "qa", "q": "Is 7 greater than 3?", "answers": ["yes"]},
    {"cat": "logic", "fmt": "qa", "q": "Is 2 + 2 equal to 5?", "answers": ["no"]},
    {"cat": "logic", "fmt": "qa", "q": "All cats are animals. Tom is a cat. Is Tom an animal?", "answers": ["yes"]},
    {"cat": "logic", "fmt": "qa", "q": "Which is bigger, 15 or 9?", "answers": ["15"]},
    # ---- simple knowledge in Q/A format ----
    {"cat": "knowledge", "fmt": "qa", "q": "What is the capital of France?", "answers": ["paris"]},
    {"cat": "knowledge", "fmt": "qa", "q": "How many days are in a week?", "answers": ["7", "seven"]},
    {"cat": "knowledge", "fmt": "qa", "q": "What color is the sky on a clear day?", "answers": ["blue"]},
    {"cat": "knowledge", "fmt": "qa", "q": "What is the chemical formula of water?", "answers": ["h2o"]},
    # ---- normal generation, scored (raw text continuation) ----
    {"cat": "gen", "fmt": "raw", "q": "The capital of France is", "answers": ["paris"]},
    {"cat": "gen", "fmt": "raw", "q": "Water freezes at a temperature of", "answers": ["0", "32"]},
    # ---- normal generation, NOT scored (you read these yourself) ----
    {"cat": "gen", "fmt": "raw", "q": "Once upon a time, in a small village,", "answers": []},
    {"cat": "gen", "fmt": "raw", "q": "Photosynthesis is the process by which", "answers": []},
    {"cat": "gen", "fmt": "raw", "q": "The most important thing to remember when learning to code is", "answers": []},
    {"cat": "gen", "fmt": "raw", "q": "def add(a, b):\n    ", "answers": []},
]

# Few-shot examples shown before every "qa" question when --fewshot is on.
# None of these appear in BANK, so no model sees a test answer.
FEWSHOT = (
    "Question: What is 14 + 9?\nAnswer: 23\n\n"
    "Question: Is 4 greater than 10?\nAnswer: No\n\n"
    "Question: What is the capital of Italy?\nAnswer: Rome\n\n"
)


def build_prompt(item, fewshot=False):
    if item["fmt"] == "qa":
        prefix = FEWSHOT if fewshot else ""
        return f"{prefix}Question: {item['q']}\nAnswer:"
    return item["q"]


# --------------------------------------------------------------------------
# 2. SCORING
#    Only the FIRST line of a "qa" continuation counts. A "qa" answer is
#    accepted if ANY of these holds:
#      1) the answer comes first       "Yes, 7 is greater than 3."
#      2) the answer ends the line     "The capital of France is Paris."
#      3) (numbers) the LAST number on the line is the answer
#                                      "12 * 12 = 144"
#    Echoing numbers from the question ("Tom has 5 apples and buys 7 more.")
#    still fails. "raw" items: answer may appear anywhere.
# --------------------------------------------------------------------------
def clean(item, text):
    if item["fmt"] == "qa":
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        return lines[0] if lines else ""
    return text


def is_correct(item, text):
    if not item["answers"]:
        return None  # not scored
    out = clean(item, text).lower()
    for ans in item["answers"]:
        a = re.escape(ans.lower())
        if item["fmt"] == "raw":
            if re.search(r"(?<![\w.])" + a + r"(?![\w])", out):
                return True
            continue
        if re.search(r"^\W*" + a + r"(?![\w])", out):        # 1) answer comes first
            return True
        if re.search(r"(?<![\w.])" + a + r"\W*$", out):      # 2) answer ends the line
            return True
        if ans.replace(",", "").isdigit():                   # 3) last number in the line
            nums = re.findall(r"\d[\d,]*(?:\.\d+)?", out)
            if nums and nums[-1].replace(",", "") == ans:
                return True
    return False


# --------------------------------------------------------------------------
# 3. MODEL WRAPPERS - each exposes generate(prompt, max_new) -> new text only
# --------------------------------------------------------------------------
class MyModel:
    def __init__(self, ckpt_path, tok_path, model_module, device, max_seq=None, rope_theta=None):
        from tokenizers import Tokenizer
        self.device = device
        self.tok = Tokenizer.from_file(tok_path)
        self.eos_id = self.tok.token_to_id("<eos>")
        mod = __import__(model_module)  # e.g. model_32k (must be importable from src\)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        cfg = ckpt.get("config", None)
        if isinstance(cfg, dict):
            cfg = mod.Config(**cfg)
        elif cfg is None:
            print("WARNING: no config stored in checkpoint, using Config() defaults")
            cfg = mod.Config()
        # RoPE theta and max_seq are NOT in the weights, so they must match training.
        if max_seq is not None:
            cfg.max_seq = max_seq
        if rope_theta is not None:
            cfg.rope_theta = rope_theta

        assert cfg.vocab_size == self.tok.get_vocab_size(), (
            f"config vocab {cfg.vocab_size} != tokenizer vocab {self.tok.get_vocab_size()}"
        )
        print("loaded config:", cfg)

        self.model = mod.SLM(cfg)
        state = ckpt.get("model", ckpt)
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.max_seq = cfg.max_seq

    @torch.no_grad()
    def generate(self, prompt, max_new):
        ids = self.tok.encode(prompt).ids
        x = torch.tensor([ids], device=self.device)
        new = []
        for _ in range(max_new):
            inp = x[:, -self.max_seq:]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=self.device.startswith("cuda")):
                out = self.model(inp)  # targets=None -> returns logits
            logits = out[0] if isinstance(out, (tuple, list)) else out
            nxt = int(torch.argmax(logits[0, -1].float()))  # greedy
            if nxt == self.eos_id:
                break
            new.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=self.device)], dim=1)
        return self.tok.decode(new)


class HFModel:
    def __init__(self, name, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def generate(self, prompt, max_new):
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------------
# 4. MAIN
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mine", "smollm", "smollm2"],
                    choices=["mine", "smollm", "smollm2"])
    ap.add_argument("--ckpt", default=r"checkpoints\reasoning_cont_best_weights.pt")
    ap.add_argument("--label", default="mine", help="column name for your model in the summary/JSON")
    ap.add_argument("--tokenizer", default=r"tokenizer\tokenizer.json")
    ap.add_argument("--model_module", default="model_32k")
    ap.add_argument("--max_seq", type=int, default=None, help="override config max_seq (e.g. 8192)")
    ap.add_argument("--rope_theta", type=float, default=None, help="override config rope_theta")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_new", type=int, default=48)
    ap.add_argument("--fewshot", action="store_true", help="prepend the same 3 examples for every model")
    ap.add_argument("--category", default=None, help="arithmetic / word / logic / knowledge / gen")
    ap.add_argument("--out", default=None,
                    help=r"default: eval_results\qa_<label>_<zeroshot|fewshot>.json")
    args = ap.parse_args()

    mode = "fewshot" if args.fewshot else "zeroshot"
    if args.out is None:
        args.out = os.path.join("eval_results", f"qa_{args.label}_{mode}.json")

    sys.path.insert(0, "src")  # so "import model_32k" works from the project root
    items = [i for i in BANK if args.category in (None, i["cat"])]

    hf_names = {"smollm": "HuggingFaceTB/SmolLM-135M", "smollm2": "HuggingFaceTB/SmolLM2-135M"}
    results = {}

    for name in args.models:
        col = args.label if name == "mine" else name
        print(f"\n{'=' * 70}\nMODEL: {col}  ({mode})\n{'=' * 70}")
        gen = (MyModel(args.ckpt, args.tokenizer, args.model_module, args.device,
                       args.max_seq, args.rope_theta)
               if name == "mine" else HFModel(hf_names[name], args.device))
        rows = []
        for it in items:
            t0 = time.time()
            text = gen.generate(build_prompt(it, args.fewshot), args.max_new)
            ok = is_correct(it, text)
            tag = {True: "PASS", False: "FAIL", None: "----"}[ok]
            print(f"[{tag}] ({it['cat']}) {it['q'][:60]!r}")
            print(f"       -> {clean(it, text)[:150]!r}  ({time.time() - t0:.1f}s)")
            rows.append({"cat": it["cat"], "q": it["q"], "output": text, "correct": ok})
        results[col] = rows
        del gen
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ---- summary table ----
    cats = sorted({i["cat"] for i in items})
    print(f"\n{'=' * 70}\nSUMMARY (correct / scored)  [{mode}]\n{'=' * 70}")
    print(f"{'category':<12}" + "".join(f"{m:>10}" for m in results))
    for c in cats:
        line = f"{c:<12}"
        for m, rows in results.items():
            sc = [r for r in rows if r["cat"] == c and r["correct"] is not None]
            line += f"{sum(r['correct'] for r in sc)}/{len(sc)}".rjust(10)
        print(line)
    line = f"{'TOTAL':<12}"
    for m, rows in results.items():
        sc = [r for r in rows if r["correct"] is not None]
        line += f"{sum(r['correct'] for r in sc)}/{len(sc)}".rjust(10)
    print(line)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full outputs to {args.out}")


if __name__ == "__main__":
    main()
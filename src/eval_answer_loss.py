import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import Config, SLM

p = argparse.ArgumentParser()
p.add_argument("--ckpt", nargs="+", required=True)
p.add_argument("--val_bin", default="data/tokenized16k/reasoning_val.bin")
p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--windows", type=int, default=200)
p.add_argument("--micro_bs", type=int, default=4)
p.add_argument("--device", default="cpu")
args = p.parse_args()

tok = Tokenizer.from_file(args.tokenizer)
EOS = tok.token_to_id("<eos>")
MARKER = tok.encode("\nAnswer:", add_special_tokens=False).ids
EQ_IDS = tok.encode(" =", add_special_tokens=False).ids
EQ = EQ_IDS[-1]
print("marker:", MARKER, "| ' =' ids:", EQ_IDS)

data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
n_win = min(args.windows, (len(data) - 1) // args.seq)


def build_masks(rows):
    B, L = rows.shape
    m = len(MARKER)
    arith = np.zeros((B, L - 1), dtype=bool)
    logic = np.zeros((B, L - 1), dtype=bool)
    for b in range(B):
        row = rows[b]
        hit = np.ones(L - m + 1, dtype=bool)
        for k, t in enumerate(MARKER):
            hit &= row[k:L - m + 1 + k] == t
        eos_pos = np.nonzero(row == EOS)[0]
        eq_pos = np.nonzero(row == EQ)[0]
        for s in np.nonzero(hit)[0]:
            before = eos_pos[eos_pos < s]
            after = eos_pos[eos_pos > s]
            lo = before[-1] if len(before) else -1
            eqs = eq_pos[(eq_pos > lo) & (eq_pos < s)]
            if len(eqs):
                q = eqs[-1]
                if 1 <= s - q - 1 <= 8:
                    arith[b, q:s - 1] = True
            elif lo >= 0 and len(after):
                e = s + len(MARKER) - 1
                logic[b, e:after[0] - 1] = True
    return arith, logic


cfg = Config()
model = SLM(cfg).to(args.device).eval()

for path in args.ckpt:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    stats = {"arith": [0.0, 0, 0], "logic": [0.0, 0, 0]}   # loss sum, tokens, correct
    with torch.no_grad():
        for i in range(0, n_win, args.micro_bs):
            starts = [j * args.seq for j in range(i, min(i + args.micro_bs, n_win))]
            rows = np.stack([data[s:s + args.seq + 1] for s in starts]).astype(np.int64)
            masks = dict(zip(("arith", "logic"), build_masks(rows)))
            x = torch.from_numpy(rows[:, :-1]).to(args.device)
            y = torch.from_numpy(rows[:, 1:]).to(args.device)
            logits = model(x).float()
            ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size),
                                 y.reshape(-1), reduction="none").view(y.shape)
            pred = logits.argmax(-1)
            for name, mk in masks.items():
                mk = torch.from_numpy(mk).to(args.device)
                stats[name][0] += ce[mk].sum().item()
                stats[name][1] += int(mk.sum())
                stats[name][2] += int((pred[mk] == y[mk]).sum())
    print(path)
    for name, (ls, n, ok) in stats.items():
        print(f"  {name:5s}: loss {ls / max(n, 1):.4f} | token acc {ok / max(n, 1):.1%} | {n:,} tokens")
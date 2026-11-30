import sys
import numpy as np
import torch
import torch.nn.functional as F

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import Config, SLM

ckpt_path = sys.argv[1]                                  # e.g. checkpoints\reasoning_cont_best_weights.pt
theta = float(sys.argv[2]) if len(sys.argv) > 2 else None   # optional new rope_theta
device = "cuda"

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg_dict = dict(ck["cfg"])
cfg_dict["max_seq"] = 16384                              # bigger RoPE tables (no weights change)
if theta is not None:
    cfg_dict["rope_theta"] = theta
cfg = Config(**cfg_dict)

model = SLM(cfg)
model.load_state_dict(ck.get("model", ck))               # cos/sin are not in the state dict
model.to(device).eval()

val = np.memmap("data/tokenized/val.bin", dtype=np.uint16, mode="r")

print(f"rope_theta = {cfg.rope_theta:,.0f}")
for L in (512, 1024, 2048, 4096, 8192, 16384):
    n_blocks = (len(val) - 1) // L
    k = min(30, n_blocks)
    blocks = np.linspace(0, n_blocks - 1, k).astype(int)
    total = 0.0
    with torch.no_grad():
        for b in blocks:
            w = np.asarray(val[b * L : b * L + L + 1]).astype(np.int64)
            x = torch.from_numpy(w[:-1])[None].to(device)
            y = torch.from_numpy(w[1:])[None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            total += F.cross_entropy(logits.float().view(-1, cfg.vocab_size), y.view(-1)).item()
    print(f"seq {L:6d}: val loss {total / k:.4f}")
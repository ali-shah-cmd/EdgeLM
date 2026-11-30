import argparse

import numpy as np
import torch

from model_32k import Config, SLM

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--theta", type=float, default=None, help="override rope_theta (to test a value before training)")
p.add_argument("--val", default="data/tokenized16k/val.bin")
p.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
args = p.parse_args()

device = "cuda"
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
cfg_dict = dict(ck["cfg"])
cfg_dict["max_seq"] = max(cfg_dict["max_seq"], max(args.lengths))     # bigger RoPE tables, no weight change
if args.theta is not None:
    cfg_dict["rope_theta"] = args.theta
cfg = Config(**cfg_dict)

model = SLM(cfg)
model.load_state_dict(ck["model"])
model.to(device).eval()

val = np.memmap(args.val, dtype=np.uint16, mode="r")

print(f"checkpoint: {args.ckpt}   rope_theta = {cfg.rope_theta:,.0f}")
for L in args.lengths:
    n_blocks = (len(val) - 1) // L
    k = min(30, n_blocks)
    blocks = np.linspace(0, n_blocks - 1, k).astype(int)
    total = 0.0
    with torch.no_grad():
        for b in blocks:
            w = np.asarray(val[b * L: b * L + L + 1]).astype(np.int64)
            x = torch.from_numpy(w[:-1])[None].to(device)
            y = torch.from_numpy(w[1:])[None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, ce = model(x, y, z_loss=0.0)       # chunked loss: low memory even at 16k
            total += ce.item()
    print(f"seq {L:6d}: val loss {total / k:.4f}")
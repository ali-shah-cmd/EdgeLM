import sys

import numpy as np
import torch
import torch.nn.functional as F

from model import Config as OldConfig, SLM as OldSLM          # your ORIGINAL src\model.py
from model_32k import Config as NewConfig, SLM as NewSLM

ckpt_path = sys.argv[1]
val_path = sys.argv[2] if len(sys.argv) > 2 else "data/tokenized16k/val.bin"

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg_dict = dict(ck["cfg"])

old = OldSLM(OldConfig(**cfg_dict))
old.load_state_dict(ck["model"])
old = old.cuda().eval()

new = NewSLM(NewConfig(**cfg_dict))
new.load_state_dict(ck["model"])
new = new.cuda().eval()

val = np.memmap(val_path, dtype=np.uint16, mode="r")
L, n = 1024, 16
blocks = np.linspace(0, (len(val) - 1) // L - 1, n).astype(int)

tot_old = tot_new = 0.0
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for b in blocks:
        w = np.asarray(val[b * L: b * L + L + 1]).astype(np.int64)
        x = torch.from_numpy(w[:-1])[None].cuda()
        y = torch.from_numpy(w[1:])[None].cuda()
        logits = old(x)
        tot_old += F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1)).item()
        _, ce = new(x, y, z_loss=0.0)
        tot_new += ce.item()

print(f"old model.py loss : {tot_old / n:.4f}")
print(f"model_32k.py loss : {tot_new / n:.4f}")
print(f"difference        : {abs(tot_new - tot_old) / n:.4f}")
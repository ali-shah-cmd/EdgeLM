import argparse
import numpy as np
import torch
import torch.nn.functional as F
from model import Config, SLM

p = argparse.ArgumentParser()
p.add_argument("--ckpt", nargs="+", required=True)
p.add_argument("--val_bin", default="data/tokenized16k/fw_val.bin")
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--micro_bs", type=int, default=4)
p.add_argument("--batches", type=int, default=50)
p.add_argument("--device", default="cpu")
args = p.parse_args()

data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
cfg = Config()
model = SLM(cfg).to(args.device).eval()

for path in args.ckpt:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    rng = np.random.default_rng(3)   # same seed as the training script, same batches
    total = 0.0
    with torch.no_grad():
        for _ in range(args.batches):
            idx = rng.integers(0, len(data) - args.seq - 1, size=args.micro_bs)
            x = np.stack([data[i:i + args.seq] for i in idx]).astype(np.int64)
            y = np.stack([data[i + 1:i + 1 + args.seq] for i in idx]).astype(np.int64)
            x = torch.from_numpy(x).to(args.device)
            y = torch.from_numpy(y).to(args.device)
            logits = model(x)
            total += F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size),
                                     y.reshape(-1)).item()
    print(f"{path}: FineWeb-Edu val loss {total / args.batches:.4f}")
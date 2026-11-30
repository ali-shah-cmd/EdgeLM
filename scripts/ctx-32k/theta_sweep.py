"""
theta_sweep.py - find which RoPE theta your checkpoint was trained with.

Idea: the weights only make sense with the position encoding they were trained
on. We measure validation loss for several theta values; the true one gives
clearly the LOWEST loss.

Run from C:\\Work\\SLM:
  python scripts\\theta_sweep.py --ckpt checkpoints\\ctx8k_best.pt --seq 1024
  python scripts\\theta_sweep.py --ckpt checkpoints\\ctx8k_best.pt --seq 4096 --windows 8
"""
import argparse, sys

import numpy as np
import torch

sys.path.insert(0, "src")
import model_32k as M

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=r"checkpoints\ctx8k_best.pt")
ap.add_argument("--val_bin", default=r"data\tokenized16k\val.bin")
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--windows", type=int, default=20)
ap.add_argument("--micro_bs", type=int, default=2)
ap.add_argument("--thetas", type=float, nargs="+",
                default=[10000, 50000, 85000, 100000, 500000, 1000000])
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

# ---- 1. build the model once ----
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
cfg = ck.get("config", None)
cfg = M.Config(**cfg) if isinstance(cfg, dict) else M.Config()
cfg.max_seq = args.seq
model = M.SLM(cfg)
state = {k.replace("_orig_mod.", ""): v for k, v in ck.get("model", ck).items()}
model.load_state_dict(state)
model.to(args.device).eval()

# ---- 2. pick the same random validation windows for every theta ----
data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)  # fixed seed -> identical windows each run
starts = rng.integers(0, len(data) - args.seq - 1, size=args.windows)
batch = np.stack([data[s:s + args.seq + 1] for s in starts]).astype(np.int64)
x = torch.from_numpy(batch[:, :-1]).to(args.device)
y = torch.from_numpy(batch[:, 1:]).to(args.device)

# ---- 3. for each theta, rebuild the RoPE tables and measure the loss ----
print(f"checkpoint: {args.ckpt} | seq {args.seq} | {args.windows} windows")
for theta in args.thetas:
    cos, sin = M.build_rope(cfg.max_seq, cfg.head_dim, theta)
    model.cos.copy_(cos)          # overwrite the buffers in place
    model.sin.copy_(sin)
    losses = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                         enabled=args.device.startswith("cuda")):
        for i in range(0, args.windows, args.micro_bs):
            _, ce = model(x[i:i + args.micro_bs], y[i:i + args.micro_bs])
            losses.append(float(ce))
    print(f"theta {theta:>10,.0f}  ->  val loss {np.mean(losses):.4f}")
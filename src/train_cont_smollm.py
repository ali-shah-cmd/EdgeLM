"""
train_cont_smollm.py

Continue training from checkpoints/reasoning_cont_best_weights.pt on:
  - the new general dataset   (data/tokenized16k/chunk_000/train.bin)
  - the reasoning synth data  (data/tokenized16k/reasoning_train.bin)

Model config is untouched (model.py defaults: max_seq 2048, rope_theta 10000).
Run from the folder that contains model.py (e.g. C:\\WORK\\SLM).
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, SLM


# ============================================================
# 1. ARGUMENTS
# ============================================================

p = argparse.ArgumentParser()

p.add_argument("--init", default="checkpoints/reasoning_cont_best_weights.pt")
p.add_argument("--resume", default=None, help="Resume this run from its own latest checkpoint.")
p.add_argument("--tag", default="smolcont")

p.add_argument("--train_bin", default="data/tokenized16k/chunk_000/train.bin")
p.add_argument("--val_bin", default="data/tokenized16k/val.bin")
p.add_argument("--reasoning_train_bin", default="data/tokenized16k/reasoning_train.bin")
p.add_argument("--reasoning_val_bin", default="data/tokenized16k/reasoning_val.bin")
p.add_argument("--reasoning_pct", type=int, default=10)

p.add_argument("--steps", type=int, default=20000)
p.add_argument("--micro_bs", type=int, default=4)
p.add_argument("--accum", type=int, default=16)
p.add_argument("--seq", type=int, default=1024)

p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--warmup_steps", type=int, default=300)
p.add_argument("--min_lr_ratio", type=float, default=0.1)

p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--snapshot_every", type=int, default=5000,
               help="Also keep a weights-only snapshot every N steps (0 = off).")

p.add_argument("--allow_repeat", action="store_true",
               help="Allow reusing general-data blocks if the chunk is too small.")
p.add_argument("--seed", type=int, default=1)

args = p.parse_args()

if min(args.steps, args.micro_bs, args.accum, args.seq) <= 0:
    raise ValueError("steps, micro_bs, accum and seq must be positive.")
if args.lr <= 0:
    raise ValueError("--lr must be positive.")
if not 0 <= args.reasoning_pct < 100:
    raise ValueError("--reasoning_pct must be between 0 and 99.")
if args.eval_every <= 0 or args.save_every <= 0:
    raise ValueError("eval_every and save_every must be positive.")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

device = "cuda"
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
rng = np.random.default_rng(args.seed)  # reasoning window sampling

use_bf16 = torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
amp_name = "bfloat16" if use_bf16 else "float32"


# ============================================================
# 2. PATHS, LOGGING, RUN CONFIG
# ============================================================

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

latest_path = f"checkpoints/{args.tag}_latest.pt"
best_general_path = f"checkpoints/{args.tag}_best_general.pt"
best_reasoning_path = f"checkpoints/{args.tag}_best_reasoning.pt"
log_json = f"logs/{args.tag}.json"
log_file = f"logs/{args.tag}.log"

if args.resume is None and os.path.exists(latest_path):
    raise RuntimeError(
        f"{latest_path} already exists. Use --resume {latest_path} or choose another --tag."
    )

tokens_per_step = args.micro_bs * args.accum * args.seq
total_tokens = tokens_per_step * args.steps

# Settings that must not change when resuming (eval/save intervals may change).
run_config = {
    "init": args.init,
    "train_bin": args.train_bin,
    "val_bin": args.val_bin,
    "reasoning_train_bin": args.reasoning_train_bin,
    "reasoning_val_bin": args.reasoning_val_bin,
    "reasoning_pct": args.reasoning_pct,
    "steps": args.steps,
    "micro_bs": args.micro_bs,
    "accum": args.accum,
    "seq": args.seq,
    "lr": args.lr,
    "warmup_steps": args.warmup_steps,
    "min_lr_ratio": args.min_lr_ratio,
    "seed": args.seed,
    "allow_repeat": args.allow_repeat,
}

training_history = {
    "start_time": datetime.now().isoformat(),
    "config": run_config,
    "metrics": [],
}


def save_metrics():
    tmp = log_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(training_history, f, indent=2)
    os.replace(tmp, log_json)


def write_log(msg):
    print(msg, flush=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ============================================================
# 3. MODEL
# ============================================================

cfg = Config()
model = SLM(cfg).to(device)


# ============================================================
# 4. DATA
# ============================================================

def open_bin(path, name, min_len):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}: {path}")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if len(data) <= min_len:
        raise ValueError(f"{name} is too small ({len(data)} tokens).")
    # Catch a wrong tokenizer early: every id must fit the embedding table.
    n = len(data)
    probe = max(int(data[: min(n, 20_000_000)].max()),
                int(data[max(0, n - 5_000_000):].max()))
    if probe >= cfg.vocab_size:
        raise RuntimeError(
            f"{name} has token id {probe} >= vocab_size {cfg.vocab_size}. "
            "It was tokenized with a different tokenizer."
        )
    write_log(f"{name}: {n:,} tokens, max id {probe}")
    return data


need = args.seq + 2
train_data = open_bin(args.train_bin, "general train", need)
val_data = open_bin(args.val_bin, "general val", need)

reasoning_train = reasoning_val = None
if args.reasoning_pct > 0:
    reasoning_train = open_bin(args.reasoning_train_bin, "reasoning train", need)
    reasoning_val = open_bin(args.reasoning_val_bin, "reasoning val", need)


def is_reasoning_seq(i):
    # Deterministic: exactly reasoning_pct of every 100 sequences.
    return ((i + 1) * args.reasoning_pct) // 100 > (i * args.reasoning_pct) // 100


# General data: every block used once, in a seeded shuffled order.
n_usable = (len(train_data) - 1) // args.seq
total_seqs = args.steps * args.accum * args.micro_bs
needed = total_seqs - (total_seqs * args.reasoning_pct) // 100

if needed > n_usable and not args.allow_repeat:
    raise ValueError(
        f"General data too small.\n  blocks needed:    {needed:,}\n"
        f"  blocks available: {n_usable:,}\n"
        "Lower --steps, build a bigger chunk, or pass --allow_repeat."
    )

order_rng = np.random.default_rng(args.seed)
parts = [order_rng.permutation(n_usable)]
count = n_usable
while count < needed:
    parts.append(order_rng.permutation(n_usable))
    count += n_usable
order = np.concatenate(parts).astype(np.int64)
if needed > n_usable:
    write_log(f"WARNING: general blocks will repeat ~{needed / n_usable:.2f}x")

sample_pos = 0  # next index into `order`
seq_idx = 0     # sequences produced so far


def get_train_batch():
    global sample_pos, seq_idx
    xs, ys = [], []
    for _ in range(args.micro_bs):
        if is_reasoning_seq(seq_idx):
            start = int(rng.integers(0, len(reasoning_train) - args.seq - 1))
            src = reasoning_train
        else:
            start = int(order[sample_pos]) * args.seq
            sample_pos += 1
            src = train_data
        xs.append(src[start:start + args.seq])
        ys.append(src[start + 1:start + 1 + args.seq])
        seq_idx += 1
    x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
    y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
    return x, y


def get_val_batch(data, batch_rng):
    idx = batch_rng.integers(0, len(data) - args.seq - 1, size=args.micro_bs)
    x = np.stack([data[i:i + args.seq] for i in idx]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + args.seq] for i in idx]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ============================================================
# 5. LOSS / OPTIMIZER / SCHEDULE / EVAL
# ============================================================

def compute_loss(x, y):
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
        logits = model(x)
    return F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))


decay, no_decay = [], []
for name, prm in model.named_parameters():
    if prm.dim() >= 2 and "emb" not in name and "table" not in name:
        decay.append(prm)
    else:
        no_decay.append(prm)

opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=args.lr, betas=(0.9, 0.95), fused=True,
)

warmup = max(1, min(args.warmup_steps, args.steps))


def get_lr(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, args.steps - warmup)))
    return args.lr * (args.min_lr_ratio +
                      (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(data, seed, n_batches):
    model.eval()
    fixed = np.random.default_rng(seed)
    total = 0.0
    for _ in range(n_batches):
        x, y = get_val_batch(data, fixed)
        total += compute_loss(x, y).item()
    model.train()
    return total / n_batches


# ============================================================
# 6. CHECKPOINTS
# ============================================================

start_step = 0
best_general = best_reasoning = float("inf")
last_general = last_reasoning = None


def save_checkpoint(path, step):
    torch.cuda.synchronize()
    ckpt = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "cfg": asdict(cfg),
        "step": step,
        "val_loss": last_general,
        "general_val_loss": last_general,
        "reasoning_val_loss": last_reasoning,
        "best_general_loss": best_general,
        "best_reasoning_loss": best_reasoning,
        "train_rng_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
        "training_history": training_history,
        "run_config": run_config,
        "sample_pos": sample_pos,
        "seq_idx": seq_idx,
    }
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    write_log(f"Checkpoint saved: {path}")


def save_snapshot(step):
    # Weights only: small, loadable by eval scripts and blend.py.
    path = f"checkpoints/{args.tag}_step{step}.pt"
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": step,
                "val_loss": float(last_general) if last_general is not None else float("nan")},
               path)
    write_log(f"Snapshot saved: {path}")


# ============================================================
# 7. INIT OR RESUME
# ============================================================

if args.resume is not None:
    if not os.path.exists(args.resume):
        raise FileNotFoundError(args.resume)
    write_log(f"Loading checkpoint: {args.resume}")
    ck = torch.load(args.resume, map_location=device, weights_only=False)

    if ck["cfg"] != asdict(cfg):
        raise RuntimeError("Model configuration differs from the checkpoint.")
    if ck["run_config"] != run_config:
        diffs = [f"{k}: saved={ck['run_config'].get(k)!r}, current={run_config[k]!r}"
                 for k in run_config if ck["run_config"].get(k) != run_config[k]]
        raise RuntimeError("Settings differ from the checkpoint:\n" + "\n".join(diffs))

    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    start_step = int(ck["step"])
    best_general = ck.get("best_general_loss", float("inf"))
    best_reasoning = ck.get("best_reasoning_loss", float("inf"))
    last_general = ck.get("general_val_loss")
    last_reasoning = ck.get("reasoning_val_loss")
    rng.bit_generator.state = ck["train_rng_state"]
    torch.set_rng_state(ck["torch_rng_state"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng_state"]])
    training_history = ck.get("training_history", training_history)
    sample_pos = int(ck["sample_pos"])
    seq_idx = int(ck["seq_idx"])

    if start_step >= args.steps:
        raise ValueError("Checkpoint already reached the requested step count.")
    if seq_idx != start_step * args.accum * args.micro_bs:
        raise RuntimeError("Checkpoint sequence counter does not match its step.")
    if sample_pos != seq_idx - (seq_idx * args.reasoning_pct) // 100:
        raise RuntimeError("Checkpoint data position is inconsistent.")
    write_log(f"Resuming from step {start_step:,}")

else:
    if not os.path.exists(args.init):
        raise FileNotFoundError(args.init)
    write_log(f"Initializing from: {args.init}")
    init = torch.load(args.init, map_location="cpu", weights_only=False)

    if isinstance(init, dict) and "model" in init:
        if "cfg" in init and init["cfg"] != asdict(cfg):
            raise RuntimeError("Config in init checkpoint differs from model.py Config().")
        state = init["model"]
    else:
        write_log("Init file looks like a raw state_dict; loading it directly.")
        state = init

    model.load_state_dict(state)  # strict: fails loudly on any mismatch
    del init, state


# ============================================================
# 8. SUMMARY + STEP-0 BASELINE
# ============================================================

print("\n========== CONTINUED TRAINING ==========")
print(f"Tag: {args.tag} | init: {args.init if args.resume is None else args.resume}")
print(f"Steps: {args.steps:,} (start {start_step:,}) | seq {args.seq} | "
      f"micro_bs {args.micro_bs} x accum {args.accum}")
print(f"Tokens/step: {tokens_per_step:,} | planned total: {total_tokens:,}")
print(f"General blocks: need {needed:,} of {n_usable:,} available")
print(f"Reasoning share: {args.reasoning_pct}% of sequences")
print(f"LR {args.lr} | warmup {warmup} | min ratio {args.min_lr_ratio} | AMP {amp_name}")
print("========================================\n")

if start_step == 0:
    g0 = evaluate(val_data, 1, 50)
    write_log(f">>> step 0 | general val loss {g0:.4f} (starting weights)")
    training_history["initial_general_val_loss"] = g0
    if reasoning_val is not None:
        r0 = evaluate(reasoning_val, 2, 20)
        write_log(f">>> step 0 | reasoning val loss {r0:.4f} (starting weights)")
        training_history["initial_reasoning_val_loss"] = r0
    save_metrics()


# ============================================================
# 9. TRAIN
# ============================================================

model.train()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()

for step in range(start_step, args.steps):

    lr = get_lr(step)
    for group in opt.param_groups:
        group["lr"] = lr

    opt.zero_grad(set_to_none=True)
    step_loss = 0.0
    for _ in range(args.accum):
        x, y = get_train_batch()
        loss = compute_loss(x, y) / args.accum
        loss.backward()
        step_loss += loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    gs = step + 1

    if gs % 10 == 0 or gs == args.steps:
        elapsed = time.time() - t0
        done = gs - start_step
        speed = tokens_per_step * done / max(elapsed, 1e-8)
        eta_h = elapsed / max(done, 1) * (args.steps - gs) / 3600
        mem = torch.cuda.max_memory_allocated() / 1e9
        tl, gn = step_loss.item(), grad_norm.item()
        write_log(f"step {gs:6d} | loss {tl:.4f} | lr {lr:.2e} | grad {gn:.2f} | "
                  f"{speed:,.0f} tok/s | {mem:.2f} GB | eta {eta_h:.1f} h")
        training_history["metrics"].append({
            "step": gs, "train_loss": tl, "learning_rate": lr, "grad_norm": gn,
            "tokens_per_second": speed, "gpu_memory_gb": mem,
            "general_val_loss": None, "reasoning_val_loss": None,
        })

    do_eval = gs % args.eval_every == 0 or gs == args.steps
    if do_eval:
        last_general = evaluate(val_data, 1, 50)
        write_log(f">>> step {gs} | general val loss {last_general:.4f}")
        last_reasoning = None
        if reasoning_val is not None:
            last_reasoning = evaluate(reasoning_val, 2, 20)
            write_log(f">>> step {gs} | reasoning val loss {last_reasoning:.4f}")

        if training_history["metrics"] and training_history["metrics"][-1]["step"] == gs:
            training_history["metrics"][-1]["general_val_loss"] = last_general
            training_history["metrics"][-1]["reasoning_val_loss"] = last_reasoning

        if last_general < best_general:
            best_general = last_general
            save_checkpoint(best_general_path, gs)
            write_log(f"New best general val loss: {best_general:.4f}")

        if last_reasoning is not None and last_reasoning < best_reasoning:
            best_reasoning = last_reasoning
            save_checkpoint(best_reasoning_path, gs)
            write_log(f"New best reasoning val loss: {best_reasoning:.4f}")

    do_save = gs % args.save_every == 0 or gs == args.steps
    if do_save:
        save_checkpoint(latest_path, gs)

    if args.snapshot_every > 0 and gs % args.snapshot_every == 0:
        save_snapshot(gs)

    if do_eval or do_save:
        save_metrics()


# ============================================================
# 10. DONE
# ============================================================

training_history["end_time"] = datetime.now().isoformat()
save_metrics()
write_log("\nContinued training completed.")
write_log(f"Latest:           {latest_path}")
write_log(f"Best general:     {best_general_path}  ({best_general:.4f})")
write_log(f"Best reasoning:   {best_reasoning_path}  ({best_reasoning:.4f})")

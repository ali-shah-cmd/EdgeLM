"""SFT training for EdgeLM using OpenThoughts prepared sequences.

Run from the project root:
    python train_sft_2048.py --base checkpoints/base_final.pt --epochs 1

The preparation script writes ids.bin/mask.bin raw arrays and meta.json.
This trainer also supports the older ids.npy/mask.npy format.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, "src")
from model import Config, SLM


def parse_args():
    p = argparse.ArgumentParser(description="EdgeLM supervised fine-tuning")
    p.add_argument("--base", default="checkpoints/base_final.pt")
    p.add_argument("--data", default="data/sft_ot_2048")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--val_fraction", type=float, default=0.02)
    p.add_argument("--eval_rows", type=int, default=400)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--resume", default=None)
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--log", default="logs/sft_2048.log")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


args = parse_args()
if args.micro_bs < 1 or args.accum < 1 or args.epochs < 1:
    raise ValueError("micro_bs, accum and epochs must be positive")
if not 0 < args.val_fraction < 0.5:
    raise ValueError("--val_fraction must be between 0 and 0.5")
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)


def log(message):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
use_fp16 = device.type == "cuda" and not use_bf16
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
log(f"Device: {device} | precision: {'BF16' if use_bf16 else ('FP16' if use_fp16 else 'FP32')}")

# Tokenizer is used for the sample response shown during validation.
tok = Tokenizer.from_file("tokenizer/tokenizer.json")
eos_id = tok.token_to_id("<eos>")
pad_id = tok.token_to_id("<pad>")
if eos_id is None or pad_id is None:
    raise ValueError("Tokenizer must contain <eos> and <pad>")

# Load model and verify that the prepared length fits the checkpoint config.
if not os.path.isfile(args.base):
    raise FileNotFoundError(f"Base checkpoint not found: {args.base}")
log(f"Loading base checkpoint: {args.base}")
base = torch.load(args.base, map_location="cpu", weights_only=False)
if "cfg" not in base or "model" not in base:
    raise KeyError("Base checkpoint must contain 'cfg' and 'model'")
cfg = Config(**base["cfg"])
model = SLM(cfg)
model.load_state_dict(base["model"], strict=True)
model.to(device)
del base

# Load metadata and dataset. Raw memmap avoids loading all SFT rows into RAM.
meta_path = os.path.join(args.data, "meta.json")
if not os.path.isfile(meta_path):
    raise FileNotFoundError(f"Dataset metadata not found: {meta_path}")
with open(meta_path, encoding="utf-8") as f:
    meta = json.load(f)

max_len = int(meta["max_len"])
if max_len > int(cfg.max_seq):
    raise ValueError(
        f"Prepared sequence length {max_len} exceeds checkpoint cfg.max_seq={cfg.max_seq}. "
        "Re-run preparation with --max_len no greater than cfg.max_seq."
    )
if max_len < 2:
    raise ValueError(f"Invalid prepared max_len={max_len}")

ids_name = meta.get("ids_file", "ids.bin")
mask_name = meta.get("mask_file", "mask.bin")
ids_path = os.path.join(args.data, ids_name)
mask_path = os.path.join(args.data, mask_name)
n_rows = int(meta["sequence_rows"])

if meta.get("storage") == "raw_memmap" or ids_name.endswith(".bin"):
    ids_all = np.memmap(ids_path, mode="r", dtype=np.uint16, shape=(n_rows, max_len))
    mask_all = np.memmap(mask_path, mode="r", dtype=np.uint8, shape=(n_rows, max_len))
    groups_name = meta.get("groups_file")
    if groups_name:
        groups_all = np.memmap(
            os.path.join(args.data, groups_name), mode="r",
            dtype=np.int32, shape=(n_rows,)
        )
    else:
        groups_all = None
else:
    ids_all = np.load(ids_path, mmap_mode="r")
    mask_all = np.load(mask_path, mmap_mode="r")
    ids_all = ids_all[:n_rows]
    mask_all = mask_all[:n_rows]
    groups_all = None

if ids_all.shape != (n_rows, max_len) or mask_all.shape != (n_rows, max_len):
    raise ValueError(f"Unexpected dataset shapes: ids={ids_all.shape}, mask={mask_all.shape}")
if n_rows < 2:
    raise ValueError("Need at least two prepared sequence rows for train/validation.")

# Split by original source example, not by chunk row. This prevents chunks
# from the same long reasoning trace appearing in both train and validation.
if groups_all is not None:
    unique_groups = np.unique(groups_all)
    if len(unique_groups) < 2:
        raise ValueError("Need at least two distinct source examples for grouped validation")
    val_group_count = max(1, int(len(unique_groups) * args.val_fraction))
    val_group_count = min(val_group_count, len(unique_groups) - 1)
    shuffled_groups = rng.permutation(unique_groups)
    val_groups = shuffled_groups[:val_group_count]
    is_val = np.isin(groups_all, val_groups)
    val_rows = np.flatnonzero(is_val)
    train_rows = np.flatnonzero(~is_val)
else:
    val_count = max(1, int(n_rows * args.val_fraction))
    val_count = min(val_count, n_rows - 1)
    permutation = rng.permutation(n_rows)
    val_rows = np.sort(permutation[:val_count])
    train_rows = permutation[val_count:]

rows_per_step = args.micro_bs * args.accum
steps_per_epoch = len(train_rows) // rows_per_step
if steps_per_epoch < 1:
    raise ValueError(
        f"Only {len(train_rows)} training rows, but micro_bs*accum={rows_per_step}. "
        "Reduce --micro_bs or --accum."
    )
total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
log(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
log(f"Model max_seq: {cfg.max_seq} | SFT sequence length: {max_len}")
log(f"Dataset sequence rows: {n_rows:,} | train: {len(train_rows):,} | val: {len(val_rows):,}")
log(f"Steps/epoch: {steps_per_epoch:,} | total steps: {total_steps:,} | rows/optimizer step: {rows_per_step}")

# AdamW. Use fused implementation on CUDA when supported by installed PyTorch.
decay, no_decay = [], []
for name, parameter in model.named_parameters():
    if not parameter.requires_grad:
        continue
    if parameter.ndim >= 2 and "emb" not in name.lower() and "table" not in name.lower():
        decay.append(parameter)
    else:
        no_decay.append(parameter)
optim_groups = [
    {"params": decay, "weight_decay": 0.01},
    {"params": no_decay, "weight_decay": 0.0},
]
try:
    optimizer = torch.optim.AdamW(
        optim_groups, lr=args.lr, betas=(0.9, 0.95),
        fused=(device.type == "cuda")
    )
except (TypeError, RuntimeError):
    optimizer = torch.optim.AdamW(
        optim_groups, lr=args.lr, betas=(0.9, 0.95)
    )

scaler = torch.cuda.amp.GradScaler(enabled=use_fp16) if device.type == "cuda" else None


def autocast():
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def get_lr(step):
    if args.warmup > 0 and step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, total_steps - args.warmup)
    progress = min(1.0, max(0.0, progress))
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def get_batch(row_indices):
    row_indices = np.sort(np.asarray(row_indices, dtype=np.int64))
    ids_np = np.asarray(ids_all[row_indices], dtype=np.int64)
    mask_np = np.asarray(mask_all[row_indices], dtype=np.bool_)
    lengths = (ids_np != pad_id).sum(axis=1)
    time_len = int(lengths.max())
    if time_len < 2:
        raise ValueError("Found a sequence with fewer than two non-padding tokens")

    ids = torch.from_numpy(ids_np[:, :time_len].copy())
    loss_mask = torch.from_numpy(mask_np[:, :time_len].copy())
    x = ids[:, :-1]
    y = ids[:, 1:].clone()
    y[~loss_mask[:, 1:]] = -100
    return x.to(device), y.to(device)


def summed_loss(x, y):
    with autocast():
        logits = model(x)
    return F.cross_entropy(
        logits.float().reshape(-1, cfg.vocab_size),
        y.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


@torch.no_grad()
def evaluate():
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    rows = val_rows[:min(args.eval_rows, len(val_rows))]
    for offset in range(0, len(rows), args.micro_bs):
        x, y = get_batch(rows[offset:offset + args.micro_bs])
        total_loss += summed_loss(x, y).item()
        total_tokens += int((y != -100).sum().item())
    model.train()
    if total_tokens == 0:
        raise ValueError("Validation data contains no assistant target tokens")
    return total_loss / total_tokens


@torch.no_grad()
def sample_reply(question, max_new_tokens=100):
    model.eval()
    prompt = [eos_id] + tok.encode(f"User: {question}\nAssistant:").ids
    prompt = prompt[-int(cfg.max_seq):]
    x = torch.tensor([prompt], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        with autocast():
            logits = model(x[:, -int(cfg.max_seq):])[:, -1, :]
        next_token = logits.argmax(dim=-1, keepdim=True)
        if int(next_token.item()) == eos_id:
            break
        x = torch.cat((x, next_token), dim=1)
    model.train()
    return tok.decode(x[0, len(prompt):].tolist(), skip_special_tokens=False)


best_val = float("inf")
start_step = 0
if args.resume:
    log(f"Loading SFT resume checkpoint: {args.resume}")
    state = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    if "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    start_step = int(state.get("step", 0))
    best_val = float(state.get("best_val", state.get("val_loss", float("inf"))))
    del state
    log(f"Resumed at optimizer step {start_step}; best validation loss={best_val:.4f}")


def save_checkpoint(filename, step, val_loss):
    path = os.path.join(args.out_dir, filename)
    temp_path = path + ".tmp"
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cfg": asdict(cfg),
        "step": step,
        "val_loss": val_loss,
        "best_val": best_val,
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    torch.save(payload, temp_path)
    os.replace(temp_path, path)
    log(f"Saved checkpoint: {path}")


initial_val = evaluate()
log(f"Initial validation loss: {initial_val:.4f} (assistant tokens only)")
if start_step >= total_steps:
    raise ValueError(
        f"Resume step {start_step} is already >= total_steps {total_steps}. "
        "Increase --max_steps or change --epochs."
    )

model.train()
start_time = time.time()
last_val = initial_val
order = None
order_epoch = -1
for step in range(start_step, total_steps):
    epoch, position = divmod(step, steps_per_epoch)
    if epoch != order_epoch:
        order = np.random.default_rng(args.seed + 1000 + epoch).permutation(train_rows)
        order_epoch = epoch
    start = position * rows_per_step
    selected_rows = order[start:start + rows_per_step]
    if len(selected_rows) != rows_per_step:
        raise RuntimeError("Internal batching error: incomplete optimizer batch")

    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    micro_batches = [
        get_batch(selected_rows[i:i + args.micro_bs])
        for i in range(0, rows_per_step, args.micro_bs)
    ]
    target_tokens = sum(int((y != -100).sum().item()) for _, y in micro_batches)
    if target_tokens == 0:
        raise ValueError(f"Optimizer step {step + 1} has no assistant target tokens")

    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for x, y in micro_batches:
        loss = summed_loss(x, y) / target_tokens
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        step_loss += loss.item()

    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    global_step = step + 1
    if global_step % 10 == 0 or global_step == total_steps:
        elapsed = max(time.time() - start_time, 1e-6)
        done = max(1, global_step - start_step)
        eta_hours = elapsed / done * (total_steps - global_step) / 3600
        log(f"step {global_step:6d}/{total_steps} | loss {step_loss:.4f} | "
            f"lr {lr:.2e} | grad {float(grad_norm):.2f} | "
            f"assistant_tokens {target_tokens:,} | ETA {eta_hours:.2f} h")

    if global_step % args.eval_every == 0 or global_step == total_steps:
        last_val = evaluate()
        log(f"VALIDATION step {global_step} | loss {last_val:.4f}")
        log("sample: " + repr(sample_reply("What is the capital of France?")))
        if last_val < best_val:
            best_val = last_val
            save_checkpoint("sft_2048_best.pt", global_step, last_val)

    if global_step % args.save_every == 0 or global_step == total_steps:
        save_checkpoint("sft_2048_latest.pt", global_step, last_val)

log("SFT training completed.")


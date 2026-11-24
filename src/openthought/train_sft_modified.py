"""Supervised fine-tuning for EdgeLM on prepared OpenThoughts data.

Run from the project root so model.py and tokenizer/tokenizer.json are found.
"""
import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

# Support both a project-root launch and a script stored under src/.
import sys
sys.path.insert(0, "src")
from model import Config, SLM


def parse_args():
    p = argparse.ArgumentParser(description="SFT fine-tuning for EdgeLM")
    p.add_argument("--base", default="checkpoints/base_final.pt",
                   help="Pretrained EdgeLM checkpoint (must contain cfg and model)")
    p.add_argument("--data", default="data/sft_ot",
                   help="Directory containing ids.npy, mask.npy and meta.json")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=0,
                   help="Optional step limit; 0 means complete requested epochs")
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--val_rows", type=int, default=1000)
    p.add_argument("--eval_rows", type=int, default=400)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--resume", default=None,
                   help="Resume an SFT checkpoint, e.g. checkpoints/sft_latest.pt")
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--log", default="logs/sft.log")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


args = parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
np_rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)


def log(message):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# Device / precision
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
use_fp16 = device.type == "cuda" and not use_bf16
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
log(f"device={device} | precision={'bf16' if use_bf16 else ('fp16' if use_fp16 else 'fp32')}")

# Tokenizer
TOKENIZER_PATH = "tokenizer/tokenizer.json"
if not os.path.isfile(TOKENIZER_PATH):
    raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")
tok = Tokenizer.from_file(TOKENIZER_PATH)
EOS = tok.token_to_id("<eos>")
PAD = tok.token_to_id("<pad>")
if EOS is None or PAD is None:
    raise ValueError("Tokenizer must contain <eos> and <pad> tokens")

# Prepared SFT data. meta.json records the number of valid rows because the
# preparation script uses memory-mapped arrays sized to the input line count.
ids_path = os.path.join(args.data, "ids.npy")
mask_path = os.path.join(args.data, "mask.npy")
meta_path = os.path.join(args.data, "meta.json")
for path in (ids_path, mask_path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prepared SFT data missing: {path}. Run prep_openthought.py first.")
ids_all = np.load(ids_path, mmap_mode="r")
mask_all = np.load(mask_path, mmap_mode="r")
if ids_all.ndim != 2 or mask_all.shape != ids_all.shape:
    raise ValueError(f"Expected matching 2D ids/mask arrays; got {ids_all.shape} and {mask_all.shape}")
if os.path.isfile(meta_path):
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    n_rows = int(meta["valid_rows"])
else:
    # Compatibility with older prep output that contains only valid rows.
    n_rows = len(ids_all)
if not 1 <= n_rows <= len(ids_all):
    raise ValueError(f"Invalid valid_rows={n_rows} for array capacity {len(ids_all)}")
ids_all = ids_all[:n_rows]
mask_all = mask_all[:n_rows]

if n_rows < 2:
    raise ValueError(f"Only {n_rows} usable examples. Need at least 2 for train/validation split.")
val_count = min(max(1, args.val_rows), max(1, n_rows // 10), n_rows - 1)
permutation = np_rng.permutation(n_rows)
val_rows = np.sort(permutation[:val_count])
train_rows = permutation[val_count:]
rows_per_step = args.micro_bs * args.accum
steps_per_epoch = max(1, len(train_rows) // rows_per_step)
total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
if total_steps < 1:
    raise ValueError("No training steps. Increase dataset size or reduce micro_bs/accum.")
log(f"data rows={n_rows:,} | train={len(train_rows):,} | val={len(val_rows):,} | "
    f"steps/epoch={steps_per_epoch:,} | total_steps={total_steps:,} | rows/step={rows_per_step}")

# Load the pretrained model.
if not os.path.isfile(args.base):
    raise FileNotFoundError(f"Base checkpoint not found: {args.base}")
log(f"Loading pretrained checkpoint: {args.base}")
base = torch.load(args.base, map_location="cpu", weights_only=False)
if "cfg" not in base or "model" not in base:
    raise KeyError("Base checkpoint must contain both 'cfg' and 'model' entries")
cfg = Config(**base["cfg"])
model = SLM(cfg)
model.load_state_dict(base["model"], strict=True)
model.to(device)
del base
log(f"Model loaded | parameters={sum(p.numel() for p in model.parameters()):,} | max_seq={cfg.max_seq}")

# Weight decay grouping. Use fused AdamW only on CUDA where supported.
decay, no_decay = [], []
for name, parameter in model.named_parameters():
    if not parameter.requires_grad:
        continue
    if parameter.ndim >= 2 and "emb" not in name.lower() and "table" not in name.lower():
        decay.append(parameter)
    else:
        no_decay.append(parameter)
opt_kwargs = {"lr": args.lr, "betas": (0.9, 0.95), "weight_decay": 0.0}
if device.type == "cuda":
    opt_kwargs["fused"] = True
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.01},
     {"params": no_decay, "weight_decay": 0.0}], **opt_kwargs
)


def autocast_context():
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    # CPU path stays full precision.
    from contextlib import nullcontext
    return nullcontext()


def get_lr(step):
    if args.warmup > 0 and step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, total_steps - args.warmup)
    progress = min(1.0, max(0.0, progress))
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def get_rows(row_ids):
    # Sorting improves locality when reading memory-mapped rows.
    row_ids = np.sort(np.asarray(row_ids, dtype=np.int64))
    ids_np = np.asarray(ids_all[row_ids], dtype=np.int64)
    mask_np = np.asarray(mask_all[row_ids], dtype=np.bool_)
    lengths = (ids_np != PAD).sum(axis=1)
    T = int(lengths.max())
    if T < 2:
        raise ValueError("Encountered an example shorter than two tokens")
    ids = torch.from_numpy(ids_np[:, :T].copy())
    mask = torch.from_numpy(mask_np[:, :T].copy())
    x = ids[:, :-1]
    y = ids[:, 1:].clone()
    y[~mask[:, 1:]] = -100
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def loss_sum(x, y):
    with autocast_context():
        logits = model(x)
    return F.cross_entropy(
        logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1),
        ignore_index=-100, reduction="sum"
    )


@torch.no_grad()
def evaluate():
    model.eval()
    total_loss, total_tokens = 0.0, 0
    rows = val_rows[:min(args.eval_rows, len(val_rows))]
    for start in range(0, len(rows), args.micro_bs):
        x, y = get_rows(rows[start:start + args.micro_bs])
        total_loss += loss_sum(x, y).item()
        total_tokens += int((y != -100).sum().item())
    model.train()
    if total_tokens == 0:
        raise ValueError("Validation set contains no assistant target tokens")
    return total_loss / total_tokens


@torch.no_grad()
def sample_reply(user_text, n_new=80):
    model.eval()
    prompt_ids = [EOS] + tok.encode(f"User: {user_text}\nAssistant:").ids
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    for _ in range(n_new):
        with autocast_context():
            logits = model(x[:, -cfg.max_seq:])[:, -1, :]
        next_id = logits.argmax(dim=-1, keepdim=True)
        if next_id.item() == EOS:
            break
        x = torch.cat((x, next_id), dim=1)
    model.train()
    return tok.decode(x[0, len(prompt_ids):].tolist(), skip_special_tokens=False)


best_val = float("inf")
start_step = 0
if args.resume:
    log(f"Resuming SFT state: {args.resume}")
    ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    start_step = int(ckpt.get("step", 0))
    best_val = float(ckpt.get("best_val", ckpt.get("val_loss", float("inf"))))
    del ckpt
    log(f"Resumed at step {start_step} | best_val={best_val:.4f}")


def save_checkpoint(filename, step, val_loss):
    path = os.path.join(args.out_dir, filename)
    temp_path = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cfg": asdict(cfg),
        "step": step,
        "val_loss": val_loss,
        "best_val": best_val,
    }, temp_path)
    os.replace(temp_path, path)
    log(f"Saved checkpoint: {path}")


initial_val = evaluate()
log(f"Initial validation loss: {initial_val:.4f} (assistant tokens only)")
if start_step >= total_steps:
    raise ValueError(f"Resume step {start_step} is already >= requested total_steps {total_steps}")

model.train()
order = None
order_epoch = -1
start_time = time.time()
last_val = initial_val

for step in range(start_step, total_steps):
    epoch, position = divmod(step, steps_per_epoch)
    if epoch != order_epoch:
        order = np.random.default_rng(args.seed + 1000 + epoch).permutation(train_rows)
        order_epoch = epoch

    start = position * rows_per_step
    step_rows = order[start:start + rows_per_step]
    # The last incomplete group in an epoch is intentionally dropped.
    if len(step_rows) < rows_per_step:
        order_epoch = -1
        continue

    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    micro_batches = [get_rows(step_rows[i:i + args.micro_bs])
                     for i in range(0, rows_per_step, args.micro_bs)]
    token_count = sum(int((y != -100).sum().item()) for _, y in micro_batches)
    if token_count == 0:
        log(f"WARNING: step {step + 1} has zero assistant target tokens; skipped")
        continue

    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for x, y in micro_batches:
        loss = loss_sum(x, y) / token_count
        loss.backward()
        step_loss += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    optimizer.step()
    global_step = step + 1

    if global_step % 10 == 0 or global_step == total_steps:
        elapsed = max(1e-6, time.time() - start_time)
        completed = max(1, global_step - start_step)
        eta_hours = (elapsed / completed) * (total_steps - global_step) / 3600
        log(f"step {global_step:6d}/{total_steps} | loss {step_loss:.4f} | "
            f"lr {lr:.2e} | grad {float(grad_norm):.2f} | "
            f"assistant_tokens {token_count:,} | ETA {eta_hours:.2f} h")

    if global_step % args.eval_every == 0 or global_step == total_steps:
        last_val = evaluate()
        log(f"VALIDATION step {global_step} | loss {last_val:.4f}")
        log("sample: " + repr(sample_reply("What is the capital of France?")))
        if last_val < best_val:
            best_val = last_val
            save_checkpoint("sft_best.pt", global_step, last_val)

    if global_step % args.save_every == 0 or global_step == total_steps:
        save_checkpoint("sft_latest.pt", global_step, last_val)

log("SFT training finished.")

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

from model_4k import Config, SLM
from shard_stream import ShardStream


# ============================================================
# 1. ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Train from scratch on streamed SmolLM2 shards mixed with reasoning data."
)

# --steps has no default on purpose: it fixes the token budget AND the
# learning-rate schedule, so you must choose it consciously.
parser.add_argument("--steps", type=int, required=True)
parser.add_argument("--micro_bs", type=int, default=2)
parser.add_argument("--accum", type=int, default=16)
parser.add_argument("--seq", type=int, default=4096)

parser.add_argument("--lr", type=float, default=6e-4)
parser.add_argument("--warmup_steps", type=int, default=500)

parser.add_argument("--eval_every", type=int, default=500)
parser.add_argument("--save_every", type=int, default=500)

parser.add_argument("--shard_dir", type=str, default="data/shards",
                    help="Folder filled by scripts/stream_prep.py.")
parser.add_argument("--shard_state", type=str, default="data/state.json",
                    help="Progress file written by scripts/stream_prep.py.")
parser.add_argument("--val_bin", type=str, default="data/val.bin")

parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--tag", type=str, default="slm128",
                    help="Prefix for this run's checkpoints and logs.")

parser.add_argument("--reasoning_pct", "--math_pct", dest="reasoning_pct",
                    type=int, default=0,
                    help="Percentage of training sequences taken from reasoning data (0 = off).")
parser.add_argument("--reasoning_bin", "--math_bin", dest="reasoning_bin",
                    type=str, default="data/tokenized/reasoning_synth_32k.bin",
                    help="Reasoning data tokenized with the 32k tokenizer.")
parser.add_argument("--reasoning_val_tokens", type=int, default=500_000)
parser.add_argument("--reasoning_eos_id", type=int, default=2)

parser.add_argument("--resume", type=str, default=None,
                    help="Resume from this run's *_latest.pt checkpoint.")

args = parser.parse_args()


# ============================================================
# 2. ARGUMENT VALIDATION
# ============================================================

if args.steps <= 0:
    raise ValueError("--steps must be positive.")
if args.micro_bs <= 0 or args.accum <= 0 or args.seq <= 0:
    raise ValueError("Batch sizes and sequence length must be positive.")
if args.lr <= 0:
    raise ValueError("--lr must be positive.")
if args.warmup_steps < 0:
    raise ValueError("--warmup_steps cannot be negative.")
if args.eval_every <= 0 or args.save_every <= 0:
    raise ValueError("Evaluation and save intervals must be positive.")
if not 0 <= args.reasoning_pct < 100:
    raise ValueError("--reasoning_pct must be between 0 and 99.")
if args.reasoning_val_tokens <= args.seq + 1:
    raise ValueError("--reasoning_val_tokens must exceed seq + 1.")
if args.reasoning_eos_id < 0 or args.reasoning_eos_id >= 65536:
    raise ValueError("Invalid EOS token ID for uint16 data.")


# ============================================================
# 3. DEVICE AND RANDOM SEEDS
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

device = "cuda"

torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

rng = np.random.default_rng(args.seed)       # reasoning window sampling
val_rng = np.random.default_rng(1)

use_bf16 = torch.cuda.is_bf16_supported()

if use_bf16:
    amp_enabled, amp_dtype, amp_name = True, torch.bfloat16, "bfloat16"
else:
    amp_enabled, amp_dtype, amp_name = False, torch.float32, "float32"


# ============================================================
# 4. OUTPUT PATHS AND LOGGING
# ============================================================

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

latest_path = f"checkpoints/{args.tag}_latest.pt"
best_fineweb_path = f"checkpoints/{args.tag}_best_fineweb.pt"
best_reasoning_path = f"checkpoints/{args.tag}_best_reasoning.pt"

log_json = f"logs/{args.tag}.json"
log_file = f"logs/{args.tag}.log"

if args.resume is None and os.path.exists(latest_path):
    raise RuntimeError(
        f"{latest_path} already exists.\n"
        f"Use --resume {latest_path} to resume it, or choose another --tag."
    )

tokens_per_step = args.micro_bs * args.accum * args.seq
total_tokens = tokens_per_step * args.steps


# ============================================================
# 5. CONFIGURATION RECORD
# ============================================================

run_config = {
    "steps": args.steps,
    "micro_bs": args.micro_bs,
    "accum": args.accum,
    "seq": args.seq,
    "lr": args.lr,
    "warmup_steps": args.warmup_steps,
    "eval_every": args.eval_every,
    "save_every": args.save_every,
    "shard_dir": args.shard_dir,
    "val_bin": args.val_bin,
    "seed": args.seed,
    "tag": args.tag,
    "reasoning_pct": args.reasoning_pct,
    "reasoning_bin": args.reasoning_bin,
    "reasoning_val_tokens": args.reasoning_val_tokens,
    "reasoning_eos_id": args.reasoning_eos_id,
}

training_history = {
    "start_time": datetime.now().isoformat(),
    "config": run_config,
    "metrics": [],
}


def save_metrics():
    temp_path = log_json + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(training_history, f, indent=2)
    os.replace(temp_path, log_json)


def write_log(message):
    print(message, flush=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# ============================================================
# 6. MODEL
# ============================================================

cfg = Config()

if args.seq > cfg.max_seq:
    raise ValueError(
        f"--seq {args.seq} is larger than Config.max_seq {cfg.max_seq}."
    )

model = SLM(cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())


# ============================================================
# 7. DATA
# ============================================================

# ---- 7A. FineWeb-style validation file (small, fixed) ----

if not os.path.exists(args.val_bin):
    raise FileNotFoundError(
        f"{args.val_bin} not found. Run scripts/stream_prep.py first "
        "(it writes the validation file while processing file 0)."
    )

val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

if len(val_data) <= args.seq + 1:
    raise ValueError("Validation dataset is too small.")

# Guard against a tokenizer / model mismatch (ids must fit the vocabulary).
val_max = int(val_data[:2_000_000].max())
if val_max >= cfg.vocab_size:
    raise ValueError(
        f"Validation data has token id {val_max} but vocab_size is "
        f"{cfg.vocab_size}. The data was tokenized with a different tokenizer."
    )

# ---- 7B. Reasoning data ----

reasoning_data = None
n_reasoning_train = 0
reasoning_val_start = 0
reasoning_val_length = 0

if args.reasoning_pct > 0:

    if not os.path.exists(args.reasoning_bin):
        raise FileNotFoundError(
            f"{args.reasoning_bin} not found. Re-tokenize the reasoning data "
            "with the 32k tokenizer, or pass --reasoning_pct 0."
        )

    reasoning_data = np.memmap(args.reasoning_bin, dtype=np.uint16, mode="r")

    if len(reasoning_data) <= args.seq + args.reasoning_val_tokens:
        raise ValueError(
            "Reasoning dataset is too small for the requested split."
        )

    r_max = int(reasoning_data.max())
    if r_max >= cfg.vocab_size:
        raise ValueError(
            f"Reasoning data has token id {r_max} but vocab_size is "
            f"{cfg.vocab_size}. It was tokenized with another tokenizer."
        )

    # Validation starts right after the first EOS past the target position,
    # so no example is split between train and validation.
    target_start = max(0, len(reasoning_data) - args.reasoning_val_tokens)

    eos_positions = np.flatnonzero(
        reasoning_data[target_start:] == args.reasoning_eos_id
    )

    if len(eos_positions) == 0:
        raise RuntimeError(
            "Could not find an EOS token in the reasoning validation region."
        )

    reasoning_val_start = target_start + int(eos_positions[0]) + 1
    n_reasoning_train = reasoning_val_start
    reasoning_val_length = len(reasoning_data) - reasoning_val_start

    if n_reasoning_train <= args.seq + 1:
        raise ValueError("Reasoning training portion is too small.")
    if reasoning_val_length <= args.seq + 1:
        raise ValueError("Reasoning validation portion is too small.")

    write_log(f"Reasoning dataset tokens: {len(reasoning_data):,}")
    write_log(f"Reasoning training tokens: {n_reasoning_train:,}")
    write_log(f"Reasoning validation tokens: {reasoning_val_length:,}")

# ---- 7C. Streaming shards ----

stream = ShardStream(
    shard_dir=args.shard_dir,
    seq=args.seq,
    seed=args.seed,
    state_path=args.shard_state,
)

seq_idx = 0     # total sequences handed out so far (both kinds)


def is_reasoning_seq(i):
    # Exactly reasoning_pct out of every 100 sequences, deterministic,
    # so it resumes correctly from seq_idx.
    return (
        ((i + 1) * args.reasoning_pct) // 100
        > (i * args.reasoning_pct) // 100
    )


# ============================================================
# 8. BATCH GENERATION
# ============================================================

def make_batch(data, indices):
    x = np.stack([data[i:i + args.seq] for i in indices]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + args.seq] for i in indices]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def get_train_batch():
    global seq_idx

    xs, ys = [], []

    for _ in range(args.micro_bs):

        if is_reasoning_seq(seq_idx):
            start = int(rng.integers(0, n_reasoning_train - args.seq - 1))
            source = reasoning_data
        else:
            source, start = stream.next_window()

        xs.append(source[start:start + args.seq])
        ys.append(source[start + 1:start + 1 + args.seq])

        seq_idx += 1

    x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
    y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)

    # Drop the memmap views so a finished shard can be deleted on Windows.
    del xs, ys, source

    return x, y


def get_val_batch(batch_rng):
    indices = batch_rng.integers(
        0, len(val_data) - args.seq - 1, size=args.micro_bs
    )
    return make_batch(val_data, indices)


def get_reasoning_val_batch(batch_rng):
    indices = reasoning_val_start + batch_rng.integers(
        0, reasoning_val_length - args.seq - 1, size=args.micro_bs
    )
    return make_batch(reasoning_data, indices)


# ============================================================
# 9. LOSS
# ============================================================

def compute_loss(x, y):
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
        logits = model(x)

    return F.cross_entropy(
        logits.float().reshape(-1, cfg.vocab_size),
        y.reshape(-1),
    )


# ============================================================
# 10. OPTIMIZER
# ============================================================

decay, no_decay = [], []

for name, p in model.named_parameters():
    if p.dim() >= 2 and "emb" not in name and "table" not in name:
        decay.append(p)
    else:
        no_decay.append(p)

opt = torch.optim.AdamW(
    [
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=args.lr,
    betas=(0.9, 0.95),
    fused=True,
)


# ============================================================
# 11. LEARNING RATE SCHEDULER
# ============================================================

warmup = max(1, min(args.warmup_steps, args.steps))
min_lr_ratio = 0.1


def get_lr(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup

    progress = (step - warmup) / max(1, args.steps - warmup)
    progress = min(1.0, max(0.0, progress))

    return args.lr * (
        min_lr_ratio
        + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    )


# ============================================================
# 12. VALIDATION
# ============================================================

@torch.no_grad()
def evaluate_fineweb(n_batches=50):
    model.eval()
    total = 0.0
    fixed_rng = np.random.default_rng(1)

    for _ in range(n_batches):
        x, y = get_val_batch(fixed_rng)
        total += compute_loss(x, y).item()

    model.train()
    return total / n_batches


@torch.no_grad()
def evaluate_reasoning(n_batches=20):
    if reasoning_data is None:
        return None

    model.eval()
    total = 0.0
    fixed_rng = np.random.default_rng(2)

    for _ in range(n_batches):
        x, y = get_reasoning_val_batch(fixed_rng)
        total += compute_loss(x, y).item()

    model.train()
    return total / n_batches


# ============================================================
# 13. CHECKPOINT STATE
# ============================================================

start_step = 0

best_fineweb_loss = float("inf")
best_reasoning_loss = float("inf")

last_fineweb_loss = None
last_reasoning_loss = None


# ============================================================
# 14. CHECKPOINT SAVING
# ============================================================

def save_checkpoint(path, step):
    torch.cuda.synchronize()

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "cfg": asdict(cfg),
        "step": step,

        "fineweb_val_loss": last_fineweb_loss,
        "best_fineweb_loss": best_fineweb_loss,
        "reasoning_val_loss": last_reasoning_loss,
        "best_reasoning_loss": best_reasoning_loss,

        "train_rng_state": rng.bit_generator.state,
        "val_rng_state": val_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),

        "training_history": training_history,
        "run_config": run_config,

        "stream_state": stream.state_dict(),
        "seq_idx": seq_idx,
    }

    temp_path = path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)

    write_log(f"Checkpoint saved: {path}")

    # Only the *latest* checkpoint is used for resuming, and it now points
    # past every finished shard, so those shards are safe to delete.
    if path == latest_path:
        n_deleted = stream.delete_consumed()
        if n_deleted:
            write_log(f"Deleted {n_deleted} used shard(s).")


# ============================================================
# 15. INITIALIZE OR RESUME
# ============================================================

if args.resume is not None:

    if not os.path.exists(args.resume):
        raise FileNotFoundError(args.resume)

    write_log(f"Loading checkpoint: {args.resume}")

    checkpoint = torch.load(args.resume, map_location=device, weights_only=False)

    required_keys = [
        "model", "optimizer", "step", "train_rng_state", "torch_rng_state",
        "cuda_rng_state", "run_config", "stream_state", "seq_idx",
    ]

    missing_keys = [k for k in required_keys if k not in checkpoint]
    if missing_keys:
        raise RuntimeError(f"Checkpoint is missing: {missing_keys}")

    if checkpoint["cfg"] != asdict(cfg):
        raise RuntimeError("Model configuration differs from the checkpoint.")

    saved_config = checkpoint["run_config"]

    if saved_config != run_config:
        differences = [
            f"{k}: saved={saved_config.get(k)!r}, current={run_config[k]!r}"
            for k in run_config
            if saved_config.get(k) != run_config[k]
        ]
        raise RuntimeError(
            "Training configuration differs from the checkpoint:\n"
            + "\n".join(differences)
            + "\nUse the original settings when resuming."
        )

    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["optimizer"])

    start_step = int(checkpoint["step"])

    best_fineweb_loss = checkpoint.get("best_fineweb_loss", float("inf"))
    best_reasoning_loss = checkpoint.get("best_reasoning_loss", float("inf"))
    last_fineweb_loss = checkpoint.get("fineweb_val_loss")
    last_reasoning_loss = checkpoint.get("reasoning_val_loss")

    rng.bit_generator.state = checkpoint["train_rng_state"]
    if "val_rng_state" in checkpoint:
        val_rng.bit_generator.state = checkpoint["val_rng_state"]

    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    torch.cuda.set_rng_state_all(
        [s.cpu() for s in checkpoint["cuda_rng_state"]]
    )

    training_history = checkpoint.get("training_history", training_history)

    seq_idx = int(checkpoint["seq_idx"])
    stream.load_state_dict(checkpoint["stream_state"])

    if start_step >= args.steps:
        raise ValueError("Checkpoint has already reached the requested steps.")

    if seq_idx != start_step * args.accum * args.micro_bs:
        raise RuntimeError("Checkpoint sequence counter does not match its step.")

    write_log(
        f"Resuming from step {start_step:,} "
        f"(shard {stream.shard_idx}, window {stream.chunk_pos})"
    )

else:
    write_log(
        f"Training from scratch (random initialization), "
        f"{n_params:,} parameters, d_model={cfg.d_model}, "
        f"max_seq={cfg.max_seq}, vocab={cfg.vocab_size}"
    )


# ============================================================
# 16. TRAINING INFORMATION
# ============================================================

web_tokens = total_tokens * (100 - args.reasoning_pct) // 100
approx_shards = math.ceil(web_tokens / 117_000_000)   # ~117M tokens per shard

print("\n========== FROM-SCRATCH TRAINING CONFIGURATION ==========")
print(f"Tag: {args.tag}")
print("Initialization: "
      + ("random weights" if args.resume is None else f"resumed from {args.resume}"))
print(f"Model parameters: {n_params:,}")
print(f"Total training steps: {args.steps:,}")
print(f"Starting step: {start_step:,}")
print(f"Micro batch: {args.micro_bs}")
print(f"Gradient accumulation: {args.accum}")
print(f"Sequence length: {args.seq}")
print(f"Tokens per step: {tokens_per_step:,}")
print(f"Planned total tokens: {total_tokens:,}")
print(f"Shards needed (approx, ~117M tokens each): {approx_shards:,}")
print(f"Shard folder: {args.shard_dir} ({stream.count_ready()} ready now)")
print(f"Validation data: {args.val_bin} ({len(val_data):,} tokens)")
print(f"Reasoning percentage: {args.reasoning_pct}%")
print(f"Peak learning rate: {args.lr}")
print(f"Warmup steps: {warmup}")
print(f"AMP precision: {amp_name}")
print(f"Validation interval: {args.eval_every}")
print(f"Checkpoint interval: {args.save_every}")
print("======================================================\n")


# ============================================================
# 17. INITIAL BASELINE VALIDATION
# ============================================================

if start_step == 0:

    initial_fineweb = evaluate_fineweb()
    write_log(f">>> step 0 | FineWeb validation loss {initial_fineweb:.4f} (starting weights)")
    training_history["initial_fineweb_val_loss"] = initial_fineweb

    if reasoning_data is not None:
        initial_reasoning = evaluate_reasoning()
        write_log(f">>> step 0 | Reasoning validation loss {initial_reasoning:.4f} (starting weights)")
        training_history["initial_reasoning_val_loss"] = initial_reasoning

    save_metrics()


# ============================================================
# 18. TRAINING LOOP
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

    global_step = step + 1

    # ---------------- progress log ----------------

    should_log = global_step % 10 == 0 or global_step == args.steps

    if should_log:

        elapsed = time.time() - t0
        completed_steps = global_step - start_step

        speed = tokens_per_step * completed_steps / max(elapsed, 1e-8)
        mem = torch.cuda.max_memory_allocated() / 1e9
        eta_h = (
            elapsed / max(completed_steps, 1)
            * (args.steps - global_step) / 3600
        )

        train_loss = step_loss.item()
        grad_value = grad_norm.item()

        write_log(
            f"step {global_step:6d} | loss {train_loss:.4f} | lr {lr:.2e} | "
            f"grad {grad_value:.2f} | {speed:,.0f} tok/s | {mem:.2f} GB | "
            f"eta {eta_h:.1f} h"
        )

        training_history["metrics"].append({
            "step": global_step,
            "train_loss": train_loss,
            "learning_rate": lr,
            "grad_norm": grad_value,
            "tokens_per_second": speed,
            "gpu_memory_gb": mem,
            "fineweb_val_loss": None,
            "reasoning_val_loss": None,
        })

    # ---------------- validation ----------------

    should_evaluate = global_step % args.eval_every == 0 or global_step == args.steps

    if should_evaluate:

        last_fineweb_loss = evaluate_fineweb()
        write_log(f">>> step {global_step} | FineWeb validation loss {last_fineweb_loss:.4f}")

        last_reasoning_loss = None

        if reasoning_data is not None:
            last_reasoning_loss = evaluate_reasoning()
            write_log(f">>> step {global_step} | Reasoning validation loss {last_reasoning_loss:.4f}")

        if (
            training_history["metrics"]
            and training_history["metrics"][-1]["step"] == global_step
        ):
            training_history["metrics"][-1]["fineweb_val_loss"] = last_fineweb_loss
            training_history["metrics"][-1]["reasoning_val_loss"] = last_reasoning_loss

        if last_fineweb_loss < best_fineweb_loss:
            best_fineweb_loss = last_fineweb_loss
            save_checkpoint(best_fineweb_path, global_step)
            write_log(f"New best FineWeb validation loss: {best_fineweb_loss:.4f}")

        if last_reasoning_loss is not None and last_reasoning_loss < best_reasoning_loss:
            best_reasoning_loss = last_reasoning_loss
            save_checkpoint(best_reasoning_path, global_step)
            write_log(f"New best reasoning validation loss: {best_reasoning_loss:.4f}")

    # ---------------- latest checkpoint ----------------

    should_save = global_step % args.save_every == 0 or global_step == args.steps

    if should_save:
        save_checkpoint(latest_path, global_step)

    if should_evaluate or should_save:
        save_metrics()


# ============================================================
# 19. TRAINING COMPLETE
# ============================================================

training_history["end_time"] = datetime.now().isoformat()
save_metrics()

write_log("\nTraining completed successfully.")
write_log(f"Latest checkpoint: {latest_path}")
write_log(f"Best FineWeb checkpoint: {best_fineweb_path}")
write_log(f"Best reasoning checkpoint: {best_reasoning_path}")
write_log(f"Training log: {log_file}")
write_log(f"Training metrics: {log_json}")
write_log("\nFinal validation results:")
write_log(f"Best FineWeb validation loss: {best_fineweb_loss:.4f}")
write_log(f"Best reasoning validation loss: {best_reasoning_loss:.4f}")
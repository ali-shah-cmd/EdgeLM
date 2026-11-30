"""
train_chunk_32.py - continued pretraining on one 5B-token chunk at a time, with a small reasoning mix.

Defaults point to the 16k-tokenizer data in data/tokenized16k (the model is 16k vocab).

NEW in this version: optional --compile (torch.compile) for more speed. Needs Triton + a C++ compiler on Windows
(pip install triton-windows, Visual Studio Build Tools). Checkpoints are always saved from the uncompiled model,
so they stay compatible with runs made without --compile.

Continue the 16k reasoning model at a longer context (see the command list):
    python src\\train_chunk_32.py --chunk 0 --tag ctx8k --init checkpoints\\reasoning_cont_best_weights.pt ^
        --fresh_optimizer --max_seq 8192 --rope_theta 85000 --seq 8192 --micro_bs 1 --accum 8 --grad_ckpt --compile --steps 5000

Interrupted? Run the SAME command with --resume checkpoints\\<tag>_latest.pt added
(and --init / --fresh_optimizer removed).

Next chunk:
    python src\\train_chunk_32.py --chunk 1 --tag c1_8k --init checkpoints\\ctx8k_final.pt ^
        --max_seq 8192 --rope_theta 85000 --seq 8192 --micro_bs 1 --accum 8 --grad_ckpt --compile --steps 5000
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

from model_32k import Config, SLM

# ==========================================
# 1. ARGUMENTS
# ==========================================
p = argparse.ArgumentParser()
p.add_argument("--chunk", type=int, default=0)
p.add_argument("--data_dir", default="data/tokenized16k")
p.add_argument("--reasoning_train", default="data/tokenized16k/reasoning_train.bin")
p.add_argument("--reasoning_val", default="data/tokenized16k/reasoning_val.bin")
p.add_argument("--reasoning_pct", type=float, default=0.05, help="share of micro-batches taken from reasoning data")
p.add_argument("--steps", type=int, default=0, help="0 = auto: one pass over the chunk")
p.add_argument("--micro_bs", type=int, default=1)
p.add_argument("--accum", type=int, default=16)
p.add_argument("--seq", type=int, default=4096)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--min_lr_ratio", type=float, default=0.1)
p.add_argument("--warmup_steps", type=int, default=500)
p.add_argument("--decay_frac", type=float, default=0.1, help="last fraction of steps used for the LR decay")
p.add_argument("--z_loss", type=float, default=1e-4)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_batches", type=int, default=100)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing: slower, much less memory")
p.add_argument("--compile", action="store_true", help="torch.compile the model for training (faster after warm-up)")  # NEW
p.add_argument("--init", type=str, default=None, help="start a NEW run from a previous checkpoint")
p.add_argument("--fresh_optimizer", action="store_true", help="with --init: do not load Adam state")
p.add_argument("--resume", type=str, default=None, help="continue THIS run after an interruption")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None, help="name for checkpoints/logs (default: chunkNNN)")
p.add_argument("--max_seq", type=int, default=None, help="override Config.max_seq (length of the RoPE tables)")
p.add_argument("--rope_theta", type=float, default=None, help="override Config.rope_theta")
p.add_argument("--vocab_size", type=int, default=None, help="override Config.vocab_size (default 16384)")
args = p.parse_args()

if args.init and args.resume:
    raise SystemExit("Use either --init (new run) or --resume (same run), not both.")

# ==========================================
# 2. INITIALIZATION
# ==========================================
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")
device = "cuda"
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

tag = args.tag or f"chunk{args.chunk:03d}"
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)
log_json = f"logs/{tag}.json"
log_file = f"logs/{tag}.log"
ckpt_latest = f"checkpoints/{tag}_latest.pt"
ckpt_best = f"checkpoints/{tag}_best.pt"
ckpt_final = f"checkpoints/{tag}_final.pt"
ckpt_final_w = f"checkpoints/{tag}_final_weights.pt"

if args.resume is None and os.path.exists(ckpt_latest):
    raise SystemExit(f"{ckpt_latest} already exists. Use --resume {ckpt_latest} or delete it.")


def write_log(message):
    print(message, flush=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# ==========================================
# 3. MODEL
# ==========================================
overrides = {}
if args.max_seq is not None:
    overrides["max_seq"] = args.max_seq
if args.rope_theta is not None:
    overrides["rope_theta"] = args.rope_theta
if args.vocab_size is not None:
    overrides["vocab_size"] = args.vocab_size
cfg = Config(**overrides)

if args.seq > cfg.max_seq:
    raise SystemExit(f"--seq {args.seq} is larger than cfg.max_seq {cfg.max_seq} (pass --max_seq)")

# raw_model is the plain model. It is used for saving/loading weights, parameters and evaluation.
# `model` is what the training loop calls: the same object, or a torch.compile wrapper around it.
raw_model = SLM(cfg).to(device)
raw_model.grad_ckpt = args.grad_ckpt
n_params = sum(p_.numel() for p_ in raw_model.parameters())
model = raw_model                                   # replaced by the compiled wrapper further down if --compile

# ==========================================
# 4. DATA
# ==========================================
chunk_dir = os.path.join(args.data_dir, f"chunk_{args.chunk:03d}")
train_data = np.memmap(os.path.join(chunk_dir, "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

use_reasoning = args.reasoning_pct > 0
if use_reasoning:
    r_train = np.memmap(args.reasoning_train, dtype=np.uint16, mode="r")
    r_val = np.memmap(args.reasoning_val, dtype=np.uint16, mode="r")


def check_ids(name, data):                           # catches data made with the wrong tokenizer
    m = int(data[:20_000_000].max())
    if m >= cfg.vocab_size:
        raise SystemExit(f"{name} has token id {m} but vocab_size is {cfg.vocab_size}: "
                         f"it was made with a different tokenizer.")


check_ids("train.bin", train_data)
check_ids("val.bin", val_data)
if use_reasoning:
    check_ids("reasoning train", r_train)
    check_ids("reasoning val", r_val)

SEQ = args.seq
n_fw_blocks = (len(train_data) - 1) // SEQ
n_val_blocks = (len(val_data) - 1) // SEQ
if n_fw_blocks < 10 or n_val_blocks < 1:
    raise SystemExit("Data too small for this sequence length.")
if use_reasoning:
    n_r_blocks = (len(r_train) - 1) // SEQ
    n_rv_blocks = (len(r_val) - 1) // SEQ
    if n_r_blocks < 1 or n_rv_blocks < 1:
        raise SystemExit("Reasoning data too small for this sequence length.")


class BlockSampler:
    """Returns block numbers in a shuffled order that is reproducible from the index alone,
    so a resumed run continues exactly where it stopped. A new shuffle starts every epoch."""

    def __init__(self, n_blocks, seed):
        self.n = n_blocks
        self.seed = seed
        self.epoch = -1
        self.perm = None

    def get(self, idx):
        epoch, pos = divmod(idx, self.n)
        if epoch != self.epoch:
            self.perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            self.epoch = epoch
        return int(self.perm[pos])


fw_sampler = BlockSampler(n_fw_blocks, args.seed * 1000 + args.chunk)
if use_reasoning:
    r_sampler = BlockSampler(n_r_blocks, args.seed * 1000 + 777)

PM = int(round(args.reasoning_pct * 10000))      # reasoning share in 1/10000, integer maths = exact


def reasoning_before(m):
    return (m * PM) // 10000


def micro_source(m):
    """Micro-batch number m -> ('r' or 'f', index inside that source). Evenly spaced, deterministic."""
    rb = reasoning_before(m)
    if reasoning_before(m + 1) > rb:
        return "r", rb
    return "f", m - rb


def read_blocks(data, blocks):
    x = np.empty((len(blocks), SEQ), dtype=np.int64)
    y = np.empty((len(blocks), SEQ), dtype=np.int64)
    for i, b in enumerate(blocks):
        s = b * SEQ
        w = np.asarray(data[s:s + SEQ + 1]).astype(np.int64)
        x[i] = w[:-1]
        y[i] = w[1:]
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True))


def get_micro(m):
    src, idx = micro_source(m)
    if src == "r":
        blocks = [r_sampler.get(idx * args.micro_bs + b) for b in range(args.micro_bs)]
        return read_blocks(r_train, blocks)
    blocks = [fw_sampler.get(idx * args.micro_bs + b) for b in range(args.micro_bs)]
    return read_blocks(train_data, blocks)


# ==========================================
# 5. STEP COUNT, LR SCHEDULE
# ==========================================
tokens_per_step = args.micro_bs * args.accum * SEQ


def fw_micros_used(M):
    return M - reasoning_before(M)


if args.steps > 0:
    total_steps = args.steps
else:
    avail = n_fw_blocks // args.micro_bs
    total_steps = max(1, int(avail / (args.accum * (1 - args.reasoning_pct))))
    while fw_micros_used((total_steps + 1) * args.accum) <= avail:
        total_steps += 1
    while total_steps > 1 and fw_micros_used(total_steps * args.accum) > avail:
        total_steps -= 1

warmup = max(1, min(args.warmup_steps, total_steps))
decay_start = int(total_steps * (1 - args.decay_frac))


def get_lr(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    if step < decay_start:
        return args.lr
    prog = (step - decay_start) / max(1, total_steps - decay_start)
    prog = min(1.0, max(0.0, prog))
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


# ==========================================
# 6. OPTIMIZER
# ==========================================
decay, no_decay = [], []
for name, p_ in raw_model.named_parameters():
    if p_.dim() >= 2 and "emb" not in name and "table" not in name:
        decay.append(p_)
    else:
        no_decay.append(p_)

opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
    lr=args.lr, betas=(0.9, 0.95), fused=True,
)


# ==========================================
# 7. VALIDATION (fixed evenly spaced blocks, same every time)
# ==========================================
def fixed_blocks(n_blocks):
    k = min(n_blocks, args.eval_batches * args.micro_bs)
    return np.linspace(0, n_blocks - 1, k).astype(int).tolist()


val_blocks = fixed_blocks(n_val_blocks)
rval_blocks = fixed_blocks(n_rv_blocks) if use_reasoning else []


@torch.no_grad()
def eval_set(data, blocks):
    # evaluation always uses the plain model, so it never triggers a recompile
    total, count = 0.0, 0
    for i in range(0, len(blocks) - args.micro_bs + 1, args.micro_bs):
        x, y = read_blocks(data, blocks[i:i + args.micro_bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, ce = raw_model(x, y, z_loss=0.0)
        total += ce.item()
        count += 1
    return total / max(1, count)


def evaluate():
    raw_model.eval()
    v = eval_set(val_data, val_blocks)
    r = eval_set(r_val, rval_blocks) if use_reasoning else None
    raw_model.train()
    return v, r


# ==========================================
# 8. HISTORY, CHECKPOINTS
# ==========================================
settings = {
    "chunk": args.chunk, "seq": SEQ, "micro_bs": args.micro_bs, "accum": args.accum,
    "total_steps": total_steps, "lr": args.lr, "min_lr_ratio": args.min_lr_ratio,
    "warmup_steps": warmup, "decay_frac": args.decay_frac, "reasoning_pct": args.reasoning_pct,
    "seed": args.seed,
}

history = {"start_time": datetime.now().isoformat(), "settings": settings, "metrics": []}
start_step = 0
best_val = float("inf")
last_val = None
last_rval = None


def save_metrics():
    tmp = log_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    os.replace(tmp, log_json)


def save_checkpoint(path, step, with_opt=True):
    torch.cuda.synchronize()
    ck = {
        "model": raw_model.state_dict(),             # always the uncompiled weights (no "_orig_mod." prefix)
        "cfg": asdict(cfg),
        "step": step,
        "settings": settings,
        "val_loss": last_val,
        "reasoning_val_loss": last_rval,
        "best_val_loss": best_val,
        "training_history": history,
    }
    if with_opt:
        ck["optimizer"] = opt.state_dict()
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    write_log(f"Checkpoint saved: {path} (step {step})")


def get_weights(ck, path):                           # clear error if the weights key has another name
    state = ck.get("model")
    if state is None:
        raise SystemExit(f"No 'model' weights in {path}. Keys found: {list(ck.keys())}")
    return state


if args.init is not None:
    write_log(f"Initialising from checkpoint: {args.init}")
    ck = torch.load(args.init, map_location="cpu", weights_only=False)

    # Only max_seq and rope_theta may differ (they do not change any weight shape), and each change
    # must be asked for explicitly, so a new theta can never be lost by accident.
    old, new = ck.get("cfg"), asdict(cfg)
    if old is not None:
        changed = {k: (old.get(k), new[k]) for k in new if old.get(k) != new[k]}
        bad = set(changed) - {"max_seq", "rope_theta"}
        if bad:
            raise SystemExit(f"Checkpoint config differs from the model config in {sorted(bad)}: {changed}")
        for k in changed:
            if getattr(args, k) is None:
                raise SystemExit(f"Checkpoint has {k}={old.get(k)} but this run would use {new[k]}. "
                                 f"Pass --{k} {old.get(k)} to keep the checkpoint's value.")
        if changed:
            write_log(f"Config changes accepted for this run (checkpoint, now): {changed}")

    raw_model.load_state_dict(get_weights(ck, args.init))
    if "optimizer" in ck and not args.fresh_optimizer:
        opt.load_state_dict(ck["optimizer"])
        write_log("Adam state loaded.")
    else:
        write_log("Adam state NOT loaded (fresh optimizer).")
    del ck

if args.resume is not None:
    write_log(f"Resuming: {args.resume}")
    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    if "optimizer" not in ck:
        raise SystemExit("This checkpoint has no optimizer state, cannot resume.")
    if ck.get("cfg") != asdict(cfg):
        raise SystemExit("Checkpoint config differs from the current config. "
                         "On --resume pass the same --max_seq and --rope_theta as the original run.")
    diff = {k: (ck["settings"].get(k), v) for k, v in settings.items() if ck["settings"].get(k) != v}
    if diff:
        raise SystemExit(f"Run settings differ from the checkpoint (saved, now): {diff}")
    raw_model.load_state_dict(get_weights(ck, args.resume))
    opt.load_state_dict(ck["optimizer"])
    start_step = ck["step"]
    best_val = ck.get("best_val_loss", float("inf"))
    last_val = ck.get("val_loss")
    last_rval = ck.get("reasoning_val_loss")
    history = ck.get("training_history", history)
    del ck
    if start_step >= total_steps:
        raise SystemExit("This run is already finished.")

# ==========================================
# 8b. OPTIONAL torch.compile (after the weights are loaded)
# ==========================================
if args.compile:
    try:
        import triton  # noqa: F401
    except ImportError:
        raise SystemExit("--compile needs Triton. On Windows: pip install triton-windows "
                         "(and install Visual Studio Build Tools). Or run without --compile.")
    write_log("Compiling the model with torch.compile (the first steps are slow while it compiles)...")
    model = torch.compile(raw_model)

# ==========================================
# 9. INFO
# ==========================================
print("\n========== TRAINING CONFIGURATION ==========")
print(f"Parameters          : {n_params:,}   (vocab {cfg.vocab_size})")
print(f"Chunk               : {args.chunk}  ({len(train_data):,} tokens in train.bin)   tag: {tag}")
print(f"Sequence length     : {SEQ}   micro_bs {args.micro_bs} x accum {args.accum}")
print(f"RoPE                : theta {cfg.rope_theta:,.0f}   max_seq {cfg.max_seq}")
print(f"Tokens per step     : {tokens_per_step:,}")
print(f"Total steps         : {total_steps:,}   (starting at {start_step:,})")
print(f"Planned tokens      : {tokens_per_step * total_steps:,}")
print(f"Reasoning share     : {args.reasoning_pct * 100:.1f}% of micro-batches")
print(f"LR                  : {args.lr}  warmup {warmup}  stable until step {decay_start}, then decay")
print(f"Gradient checkpoint : {args.grad_ckpt}")
print(f"torch.compile       : {args.compile}")
print("============================================\n")

# ==========================================
# 10. TRAINING LOOP
# ==========================================
raw_model.train()
torch.cuda.reset_peak_memory_stats()
t_last = time.time()
steps_since_log = 0
done = start_step
skipped = 0

try:
    for step in range(start_step, total_steps):
        lr = get_lr(step)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_ce = torch.zeros((), device=device)

        for a in range(args.accum):
            x, y = get_micro(step * args.accum + a)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, ce = model(x, y, z_loss=args.z_loss)
            (loss / args.accum).backward()
            step_ce += ce.detach() / args.accum

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            opt.step()
        else:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            write_log(f"step {step + 1}: non-finite gradient, update skipped (total skipped {skipped})")

        done = step + 1
        steps_since_log += 1

        # the first step includes compile time: do not count it in the tokens/s figure
        if args.compile and done == start_step + 1:
            torch.cuda.synchronize()
            t_last = time.time()
            steps_since_log = 0

        # ---- logging ----
        if done % 10 == 0 or done == total_steps:
            now = time.time()
            speed = tokens_per_step * max(steps_since_log, 1) / max(now - t_last, 1e-8)
            t_last, steps_since_log = now, 0
            mem = torch.cuda.max_memory_allocated() / 1e9
            tl = step_ce.item()
            gv = grad_norm.item()
            write_log(f"step {done:6d} | loss {tl:.4f} | lr {lr:.2e} | grad {gv:.2f} | "
                      f"{speed:,.0f} tok/s | {mem:.2f} GB")
            history["metrics"].append({"step": done, "train_loss": tl, "learning_rate": lr,
                                       "grad_norm": gv, "tokens_per_second": speed,
                                       "gpu_memory_gb": mem, "val_loss": None, "reasoning_val_loss": None})

        # ---- validation ----
        should_eval = done % args.eval_every == 0 or done == total_steps
        if should_eval:
            last_val, last_rval = evaluate()
            msg = f">>> step {done} | validation loss {last_val:.4f}"
            if last_rval is not None:
                msg += f" | reasoning val loss {last_rval:.4f}"
            write_log(msg)
            if history["metrics"] and history["metrics"][-1]["step"] == done:
                history["metrics"][-1]["val_loss"] = last_val
                history["metrics"][-1]["reasoning_val_loss"] = last_rval
            if last_val < best_val:
                best_val = last_val
                save_checkpoint(ckpt_best, done, with_opt=False)
                write_log(f"New best validation loss: {best_val:.4f}")

        # ---- periodic save ----
        should_save = done % args.save_every == 0 or done == total_steps
        if should_save:
            save_checkpoint(ckpt_latest, done)
        if should_eval or should_save:
            save_metrics()

except KeyboardInterrupt:
    write_log(f"\nInterrupted. Saving state after {done} completed steps...")
    save_checkpoint(ckpt_latest, done)
    save_metrics()
    write_log(f"Resume with the SAME arguments plus: --resume {ckpt_latest}")
    raise SystemExit(0)

# ==========================================
# 11. DONE
# ==========================================
history["end_time"] = datetime.now().isoformat()
save_checkpoint(ckpt_final, done)                               # model + Adam state: use for --init of the next run
torch.save({"model": raw_model.state_dict(), "cfg": asdict(cfg), "step": done}, ckpt_final_w)   # weights only
save_metrics()
write_log("\nRun finished.")
write_log(f"Next run: --init {ckpt_final} (with the same --max_seq / --rope_theta)")
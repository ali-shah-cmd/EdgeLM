"""
prep_chunk.py - download + tokenize the SmolLM2-135M-100B parquet files IN ORDER, 5B tokens per chunk.

    python scripts\\prep_chunk.py --val          # once: held-out validation tokens (the LAST parquet file)
    python scripts\\prep_chunk.py --chunk 0      # first 5B tokens
    python scripts\\prep_chunk.py --chunk 1      # next 5B tokens, starts exactly where chunk 0 stopped
    ...

Each parquet file is downloaded, tokenized straight into data/tokenized/chunk_XXX/train.bin and then
deleted, so the disk only ever holds the finished .bin files (about 10 GB per 5B tokens) plus one parquet.

Safe to stop and restart: progress is saved after every parquet file.
"""

import argparse
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

REPO = "EleutherAI/SmolLM2-135M-100B"
MAX_CHARS = 100_000          # same per-document cap that train_tokenizer_new.py used
BATCH = 1000                 # documents per tokenizer call

p = argparse.ArgumentParser()
p.add_argument("--chunk", type=int, default=None, help="chunk number: 0, 1, 2, ...")
p.add_argument("--val", action="store_true", help="build data/tokenized/val.bin from the last parquet file")
p.add_argument("--tokens", type=int, default=5_000_000_000, help="tokens per chunk")
p.add_argument("--val_tokens", type=int, default=10_000_000)
p.add_argument("--tokenizer", default="tokenizer_32k/tokenizer.json")
p.add_argument("--out_dir", default="data/tokenized")
p.add_argument("--dl_dir", default="data/_download")
args = p.parse_args()

if args.val == (args.chunk is not None):
    p.error("give exactly one of --val or --chunk N")

tok = Tokenizer.from_file(args.tokenizer)
EOS = tok.token_to_id("<eos>")
assert tok.get_vocab_size() <= 65536, "uint16 cannot hold this vocabulary"

# ---- file list (same ordering rule as the tokenizer script) ----
files = sorted(n for n in HfApi().list_repo_files(REPO, repo_type="dataset") if n.endswith(".parquet"))
train_files = files[:-1]       # training chunks come from these, in order
val_file = files[-1]           # never used for training
print(f"{len(files)} parquet files | training files: {len(train_files)} | validation file: {val_file}")

os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.dl_dir, exist_ok=True)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def download(fname):
    for attempt in range(1, 6):
        try:
            return hf_hub_download(REPO, fname, repo_type="dataset", local_dir=args.dl_dir)
        except Exception as e:                       # network hiccup: wait and try again
            print(f"download failed ({e}); retry {attempt}/5")
            time.sleep(10 * attempt)
    raise SystemExit("Download kept failing. Check the internet connection and run the same command again.")


def fill(out_path, progress_path, names, start_file, start_row, target):
    """Tokenize documents from names[start_file:] (skipping start_row rows of the first file)
    into out_path until `target` tokens are written. Returns the final progress dict."""
    if os.path.exists(progress_path):
        prog = json.load(open(progress_path, encoding="utf-8"))
        if prog.get("done"):
            print("Already finished:", prog)
            return prog
        tokens = prog["tokens"]
        fi, row0 = prog["next_file"], prog["next_row"]
        print(f"Resuming at file {fi}, {tokens:,} tokens already written")
    else:
        tokens, fi, row0 = 0, start_file, start_row

    mode = "r+b" if os.path.exists(out_path) else "wb"
    t0 = time.time()
    tokens_at_t0 = tokens
    with open(out_path, mode) as out:
        out.truncate(tokens * 2)            # drop anything written after the last saved progress
        out.seek(tokens * 2)

        while tokens < target and fi < len(names):
            print(f"\n[{fi}] {names[fi]}  (rows to skip: {row0:,})")
            path = download(names[fi])
            pf = pq.ParquetFile(path)
            row = 0
            stopped_inside = False

            for batch in pf.iter_batches(batch_size=BATCH, columns=["text"]):
                n = batch.num_rows
                if row + n <= row0:                       # this batch was used by the previous chunk
                    row += n
                    continue
                texts = batch.column("text").to_pylist()
                texts = texts[max(0, row0 - row):]
                row += n

                encs = tok.encode_batch([t[:MAX_CHARS] for t in texts])
                arr = np.concatenate([np.array(e.ids + [EOS], dtype=np.uint16) for e in encs])
                arr.tofile(out)
                tokens += len(arr)

                if (row // BATCH) % 20 == 0:
                    rate = (tokens - tokens_at_t0) / max(time.time() - t0, 1e-6)
                    print(f"  {tokens:,} / {target:,} tokens | {rate / 1e6:.2f}M tok/s", flush=True)
                if tokens >= target:
                    stopped_inside = row < pf.metadata.num_rows
                    break

            total_rows = pf.metadata.num_rows
            try:
                pf.close()
            except AttributeError:
                pass
            del pf
            try:
                os.remove(path)                          # free the disk
            except OSError as e:
                print("could not delete", path, e)

            if tokens >= target and stopped_inside:
                fi, row0 = fi, row                       # next chunk continues inside this file
            else:
                fi, row0 = fi + 1, 0

            out.flush()
            os.fsync(out.fileno())
            finished = tokens >= target or fi >= len(names)
            prog = {"tokens": tokens, "next_file": fi, "next_row": row0, "done": finished,
                    "first_file": start_file, "file_rows_total": total_rows}
            save_json(progress_path, prog)

    return prog


if args.val:
    out_path = os.path.join(args.out_dir, "val.bin")
    prog = fill(out_path, os.path.join(args.out_dir, "val_progress.json"), [val_file], 0, 0, args.val_tokens)
    label = "validation"
else:
    chunk_dir = os.path.join(args.out_dir, f"chunk_{args.chunk:03d}")
    os.makedirs(chunk_dir, exist_ok=True)
    if args.chunk == 0:
        start_file, start_row = 0, 0
    else:
        prev = os.path.join(args.out_dir, f"chunk_{args.chunk - 1:03d}", "progress.json")
        if not os.path.exists(prev) or not json.load(open(prev, encoding="utf-8")).get("done"):
            raise SystemExit(f"Chunk {args.chunk - 1} is not finished. Build chunks in order.")
        pv = json.load(open(prev, encoding="utf-8"))
        start_file, start_row = pv["next_file"], pv["next_row"]
    print(f"Chunk {args.chunk} starts at file {start_file} ({train_files[start_file]}), row {start_row:,}")
    out_path = os.path.join(chunk_dir, "train.bin")
    prog = fill(out_path, os.path.join(chunk_dir, "progress.json"), train_files, start_file, start_row, args.tokens)
    label = f"chunk {args.chunk}"

print(f"\n{label}: {prog['tokens']:,} tokens written to {out_path}")
print(f"next data starts at file {prog['next_file']}, row {prog['next_row']:,}")

# ---- sanity check ----
data = np.memmap(out_path, dtype=np.uint16, mode="r")
print("max token id:", int(data[:50_000_000].max()), "(must be below", tok.get_vocab_size(), ")")
print("--- first 100 tokens decoded ---")
print(tok.decode(data[:100].tolist(), skip_special_tokens=False))
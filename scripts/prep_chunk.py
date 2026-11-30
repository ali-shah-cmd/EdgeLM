
"""
prep_chunk.py - Download and tokenize SmolLM2-135M-100B parquet files in order.

Features:
- 5B tokens per chunk by default.
- Last parquet file reserved for validation.
- Deletes each downloaded parquet after its tokenization progress is safely saved.
- Reuses a parquet left behind if interrupted before progress is saved.
- Resumes tokenization using progress JSON.
- Writes uint16 token IDs.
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

MAX_CHARS = 100_000
BATCH = 1000

p = argparse.ArgumentParser()

p.add_argument("--chunk", type=int, default=None)
p.add_argument("--val", action="store_true")
p.add_argument("--tokens", type=int, default=5_000_000_000) #3.5B
p.add_argument("--val_tokens", type=int, default=10_000_000)
p.add_argument("--tokenizer", default="tokenizer_32k/tokenizer.json")
p.add_argument("--out_dir", default="data/tokenized")
p.add_argument("--dl_dir", default="data/_download")

args = p.parse_args()

if args.val == (args.chunk is not None):
    p.error("give exactly one of --val or --chunk N")

if args.chunk is not None and args.chunk < 0:
    p.error("--chunk must be >= 0")

if args.tokens <= 0 or args.val_tokens <= 0:
    p.error("token targets must be positive")

# --------------------------------------------------
# TOKENIZER
# --------------------------------------------------

tok = Tokenizer.from_file(args.tokenizer)

EOS = tok.token_to_id("<eos>")

if EOS is None:
    raise SystemExit("Tokenizer does not contain <eos>")

assert tok.get_vocab_size() <= 65536, (
    "uint16 cannot hold this vocabulary"
)

# --------------------------------------------------
# FILE LIST
# --------------------------------------------------

files = sorted(
    n for n in HfApi().list_repo_files(
        REPO,
        repo_type="dataset"
    )
    if n.endswith(".parquet")
)

train_files = files[:-1]
val_file = files[-1]

print(
    f"{len(files)} parquet files | "
    f"training files: {len(train_files)} | "
    f"validation file: {val_file}"
)

os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.dl_dir, exist_ok=True)


# --------------------------------------------------
# PROGRESS
# --------------------------------------------------

def save_json(path, obj):
    tmp = path + ".tmp"

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)


# --------------------------------------------------
# DOWNLOAD / REUSE
# --------------------------------------------------

def download(fname):
    """
    Reuse an existing local parquet file.
    Otherwise download it through Hugging Face Hub.
    """

    local_path = os.path.join(args.dl_dir, fname)

    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    # Reuse an existing complete local file.
    if os.path.isfile(local_path):
        try:
            pf = pq.ParquetFile(local_path)
            rows = pf.metadata.num_rows
            pf.close()

            if rows > 0:
                print(
                    f"Reusing existing parquet: {local_path}"
                )
                return local_path

        except Exception as e:
            print(
                f"Existing parquet is invalid, "
                f"downloading again: {e}"
            )

        try:
            os.remove(local_path)
        except OSError:
            pass

    # Download only if the local file is missing.
    for attempt in range(1, 6):

        try:
            path = hf_hub_download(
                repo_id=REPO,
                filename=fname,
                repo_type="dataset",
                local_dir=args.dl_dir
            )

            # Verify the downloaded parquet.
            pf = pq.ParquetFile(path)
            rows = pf.metadata.num_rows
            pf.close()

            if rows <= 0:
                raise RuntimeError(
                    "Downloaded parquet contains no rows"
                )

            print(f"Download ready: {path}")

            return path

        except Exception as e:

            print(
                f"Download failed: {e} "
                f"| retry {attempt}/5"
            )

            time.sleep(10 * attempt)

    raise SystemExit(
        "Download failed repeatedly. "
        "Check internet connection and retry."
    )


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def fill(
    out_path,
    progress_path,
    names,
    start_file,
    start_row,
    target
):

    """
    Tokenize files in order.

    Progress is saved after each parquet file.
    """

    if os.path.exists(progress_path):

        with open(progress_path, encoding="utf-8") as f:
            prog = json.load(f)

        if prog.get("done"):

            if prog["tokens"] >= target:
                print("Already finished:", prog)
                return prog

            print(
                "Previous progress marked done but target "
                "is larger. Continuing."
            )

        tokens = prog["tokens"]
        fi = prog["next_file"]
        row0 = prog["next_row"]

        print(
            f"Resuming at file {fi}, "
            f"{tokens:,} tokens already written"
        )

    else:

        tokens = 0
        fi = start_file
        row0 = start_row

    mode = "r+b" if os.path.exists(out_path) else "wb"

    t0 = time.time()
    tokens_at_t0 = tokens

    with open(out_path, mode) as out:

        # Remove any data beyond the last saved progress.
        out.truncate(tokens * 2)
        out.seek(tokens * 2)

        while tokens < target and fi < len(names):

            print(
                f"\n[{fi}] {names[fi]} "
                f"(rows to skip: {row0:,})"
            )

            path = download(names[fi])

            pf = pq.ParquetFile(path)

            row = 0
            stopped_inside = False

            total_rows = pf.metadata.num_rows

            for batch in pf.iter_batches(
                batch_size=BATCH,
                columns=["text"]
            ):

                n = batch.num_rows

                if row + n <= row0:
                    row += n
                    continue

                texts = batch.column("text").to_pylist()

                texts = texts[
                    max(0, row0 - row):
                ]

                row += n

                texts = [
                    (t or "")[:MAX_CHARS]
                    for t in texts
                ]

                encs = tok.encode_batch(texts)

                arr = np.concatenate([
                    np.array(
                        e.ids + [EOS],
                        dtype=np.uint16
                    )
                    for e in encs
                ])

                arr.tofile(out)

                tokens += len(arr)

                if (row // BATCH) % 20 == 0:

                    rate = (
                        tokens - tokens_at_t0
                    ) / max(
                        time.time() - t0,
                        1e-6
                    )

                    print(
                        f"  {tokens:,} / {target:,} tokens "
                        f"| {rate / 1e6:.2f}M tok/s",
                        flush=True
                    )

                if tokens >= target:

                    stopped_inside = row < total_rows
                    break

            try:
                pf.close()
            except AttributeError:
                pass

            del pf

            if tokens >= target and stopped_inside:

                fi, row0 = fi, row

            else:

                fi, row0 = fi + 1, 0

            out.flush()
            os.fsync(out.fileno())

            finished = (
                tokens >= target or fi >= len(names)
            )

            prog = {
                "tokens": tokens,
                "next_file": fi,
                "next_row": row0,
                "done": finished,
                "first_file": start_file,
                "file_rows_total": total_rows
            }

            save_json(progress_path, prog)

            # Delete this parquet only after output data is flushed and progress
            # is saved. If interrupted before this point, it remains available
            # for a restart; if deletion fails, tokenization can still continue.
            try:
                os.remove(path)
                print(f"Deleted processed parquet to save disk space: {path}")
            except OSError as e:
                print(f"Could not delete processed parquet {path}: {e}")

            print(
                f"Progress saved: "
                f"{tokens:,} tokens | "
                f"next file {fi}, row {row0:,}"
            )

    return prog


# --------------------------------------------------
# VALIDATION OR TRAINING CHUNK
# --------------------------------------------------

if args.val:

    out_path = os.path.join(
        args.out_dir,
        "val.bin"
    )

    progress_path = os.path.join(
        args.out_dir,
        "val_progress.json"
    )

    prog = fill(
        out_path,
        progress_path,
        [val_file],
        0,
        0,
        args.val_tokens
    )

    label = "validation"

else:

    chunk_dir = os.path.join(
        args.out_dir,
        f"chunk_{args.chunk:03d}"
    )

    os.makedirs(chunk_dir, exist_ok=True)

    if args.chunk == 0:

        start_file = 0
        start_row = 0

    else:

        prev = os.path.join(
            args.out_dir,
            f"chunk_{args.chunk - 1:03d}",
            "progress.json"
        )

        if not os.path.exists(prev):
            raise SystemExit(
                f"Chunk {args.chunk - 1} is not finished."
            )

        with open(prev, encoding="utf-8") as f:
            pv = json.load(f)

        if not pv.get("done"):
            raise SystemExit(
                f"Chunk {args.chunk - 1} is not finished."
            )

        start_file = pv["next_file"]
        start_row = pv["next_row"]

    if start_file >= len(train_files):
        raise SystemExit(
            "No more training parquet files remain."
        )

    print(
        f"Chunk {args.chunk} starts at file "
        f"{start_file} ({train_files[start_file]}), "
        f"row {start_row:,}"
    )

    out_path = os.path.join(
        chunk_dir,
        "train.bin"
    )

    progress_path = os.path.join(
        chunk_dir,
        "progress.json"
    )

    prog = fill(
        out_path,
        progress_path,
        train_files,
        start_file,
        start_row,
        args.tokens
    )

    label = f"chunk {args.chunk}"


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print(
    f"\n{label}: {prog['tokens']:,} "
    f"tokens written to {out_path}"
)

print(
    f"Next data starts at file "
    f"{prog['next_file']}, "
    f"row {prog['next_row']:,}"
)

# --------------------------------------------------
# SANITY CHECK
# --------------------------------------------------

data = np.memmap(
    out_path,
    dtype=np.uint16,
    mode="r"
)

print(
    "max token id:",
    int(data[:min(len(data), 50_000_000)].max()),
    "(must be below",
    tok.get_vocab_size(),
    ")"
)

print("--- first 100 tokens decoded ---")

print(
    tok.decode(
        data[:100].tolist(),
        skip_special_tokens=False
    )
)

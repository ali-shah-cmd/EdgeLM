import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer


# ============================================================
# CONFIGURATION
# ============================================================

REPO = "EleutherAI/SmolLM2-135M-100B"

TOK_PATH = "tokenizer32k/tokenizer.json"

SHARD_DIR = "data/shards"
TMP_DIR = "data/tmp_download"

VAL_PATH = "data/val.bin"
STATE_PATH = "data/state.json"

# Pause downloading when this many finished shards are waiting (~5 GB)
MAX_READY = 20

# Testing only: process this many files in ONE session, then stop.
# None = no per-session limit (use this for the real run)
STOP_AFTER = None

# Absolute limit: only files 0..LAST_FILE-1 are ever used.
# 95 files ~ 11B tokens, about 10% above the 10B needed for
# --steps 76000, in case some files hold fewer tokens.
LAST_FILE = 95

BATCH_SIZE = 1000

# Save one document out of every 100 for validation
VAL_EVERY = 100


# ============================================================
# INITIALIZATION
# ============================================================

os.makedirs(SHARD_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

tok = Tokenizer.from_file(TOK_PATH)

EOS = tok.token_to_id("<eos>")

if EOS is None:
    raise ValueError("Tokenizer does not contain <eos> token")

VOCAB_SIZE = tok.get_vocab_size()

if VOCAB_SIZE > 65536:
    raise ValueError("Vocabulary is too large for uint16 storage")

print("vocab size:", VOCAB_SIZE, "| eos id:", EOS)


# ============================================================
# GET DATASET FILES
# ============================================================

files = sorted(
    n for n in HfApi().list_repo_files(
        REPO,
        repo_type="dataset"
    )
    if n.endswith(".parquet")
)

print(f"{len(files)} parquet files")

end_file = min(LAST_FILE, len(files))

print(f"Using files 0..{end_file - 1} ({end_file} files)")


# ============================================================
# RESUME STATE
# ============================================================

if os.path.exists(STATE_PATH):
    with open(STATE_PATH, "r") as f:
        state = json.load(f)
else:
    state = {"next_file": 0}

start_file = state["next_file"]

print(f"Starting at file {start_file}")


def save_state(next_file):

    temp_state = STATE_PATH + ".tmp"

    with open(temp_state, "w") as f:
        json.dump({"next_file": next_file}, f)

    os.replace(temp_state, STATE_PATH)


# ============================================================
# COUNT READY SHARDS
# ============================================================

def ready_shards():

    return sum(
        name.endswith(".bin")
        for name in os.listdir(SHARD_DIR)
    )


# ============================================================
# PROCESS DATASET
# ============================================================

done_now = 0

for i in range(start_file, end_file):

    if STOP_AFTER is not None and done_now >= STOP_AFTER:
        print("STOP_AFTER reached.")
        break

    final = os.path.join(
        SHARD_DIR,
        f"shard_{i:05d}.bin"
    )

    tmp = final + ".tmp"

    # --------------------------------------------------------
    # Skip an already completed shard
    # --------------------------------------------------------

    if os.path.exists(final):

        print(f"Skipping existing shard: {final}")

        save_state(i + 1)
        continue

    # --------------------------------------------------------
    # Disk backpressure
    # --------------------------------------------------------

    while ready_shards() >= MAX_READY:

        print(
            f"{ready_shards()} shards ready. "
            "Waiting for training to consume them..."
        )

        time.sleep(30)

    # --------------------------------------------------------
    # Download parquet
    # --------------------------------------------------------

    print(f"\nDownloading: {files[i]}")

    parquet_path = hf_hub_download(
        repo_id=REPO,
        filename=files[i],
        repo_type="dataset",
        local_dir=TMP_DIR
    )

    print("Downloaded:", parquet_path)

    # --------------------------------------------------------
    # Validation output (first shard only)
    # --------------------------------------------------------

    val_f = None

    if i == 0 and not os.path.exists(VAL_PATH):
        val_f = open(VAL_PATH, "wb")

    doc_id = 0
    n_tokens = 0

    try:

        # ----------------------------------------------------
        # Tokenize and write temporary binary shard
        # ----------------------------------------------------

        with open(tmp, "wb") as out:

            with pq.ParquetFile(parquet_path) as pf:

                for batch in pf.iter_batches(
                    batch_size=BATCH_SIZE,
                    columns=["text"]
                ):

                    texts = batch.column("text").to_pylist()

                    encoded = tok.encode_batch(texts)

                    for enc in encoded:

                        arr = np.asarray(
                            enc.ids + [EOS],
                            dtype=np.uint16
                        )

                        if val_f is not None and doc_id % VAL_EVERY == 0:

                            arr.tofile(val_f)

                        else:

                            arr.tofile(out)
                            n_tokens += len(arr)

                        doc_id += 1

        # ----------------------------------------------------
        # Close validation file
        # ----------------------------------------------------

        if val_f is not None:
            val_f.close()
            val_f = None

        # ----------------------------------------------------
        # Verify temporary shard
        # ----------------------------------------------------

        if not os.path.exists(tmp):
            raise FileNotFoundError(
                f"Temporary shard was not created: {tmp}"
            )

        if os.path.getsize(tmp) == 0:
            raise RuntimeError(
                f"Temporary shard is empty: {tmp}"
            )

        # ----------------------------------------------------
        # Atomic rename
        # ----------------------------------------------------

        os.replace(tmp, final)

        # ----------------------------------------------------
        # Delete downloaded parquet
        # ----------------------------------------------------

        try:
            os.remove(parquet_path)

        except PermissionError:
            print(
                "Warning: Could not delete parquet file. "
                "It will remain on disk."
            )

        # ----------------------------------------------------
        # Save progress
        # ----------------------------------------------------

        save_state(i + 1)

        done_now += 1

        size_gb = os.path.getsize(final) / (1024 ** 3)

        print(
            f"Completed {i + 1}/{end_file} "
            f"-> {final}\n"
            f"Documents: {doc_id:,}\n"
            f"Training tokens: {n_tokens:,}\n"
            f"Shard size: {size_gb:.3f} GB",
            flush=True
        )

    finally:

        if val_f is not None:
            val_f.close()


print("\n================================")
print("PREPROCESSING FINISHED / PAUSED")
print("================================")

print("Next file:", json.load(open(STATE_PATH))["next_file"])
print("Completed shards:", ready_shards())
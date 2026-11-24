"""Prepare OpenThoughts JSONL for EdgeLM SFT using disk-backed arrays.

Run from the project root. Output: data/sft_ot/{ids.npy,mask.npy,meta.json}
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from chat_format import build_example, IGNORE, tok

IN_PATH = "data/raw/openthoughts_114k.jsonl"
OUT_DIR = "data/sft_ot"
MAX_LEN = 1024
PAD = tok.token_to_id("<pad>")
PROGRESS_EVERY = 500


def count_lines(path):
    """Count JSONL records quickly so output arrays can be memory-mapped."""
    count = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            count += chunk.count(b"\n")
        # Include a final line without a trailing newline.
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                count += 1
    return count


def main():
    if not os.path.isfile(IN_PATH):
        raise FileNotFoundError(f"Input JSONL not found: {IN_PATH}")
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Input: {IN_PATH}", flush=True)
    print("Counting input records...", flush=True)
    capacity = count_lines(IN_PATH)
    if capacity == 0:
        raise ValueError("Input JSONL is empty")
    print(f"Found {capacity:,} JSONL records. Allocating disk-backed arrays...", flush=True)

    ids_path = os.path.join(OUT_DIR, "ids.npy")
    mask_path = os.path.join(OUT_DIR, "mask.npy")
    # uint16 is sufficient for this project's 32,768-token vocabulary.
    ids_arr = np.lib.format.open_memmap(
        ids_path, mode="w+", dtype=np.uint16, shape=(capacity, MAX_LEN)
    )
    mask_arr = np.lib.format.open_memmap(
        mask_path, mode="w+", dtype=np.uint8, shape=(capacity, MAX_LEN)
    )
    ids_arr[:] = PAD
    mask_arr[:] = 0

    total = kept = too_long = malformed = 0
    start_time = time.time()
    last_report = start_time

    with open(IN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            total += 1
            try:
                record = json.loads(line)
                msgs = record.get("messages", [])
                # Current OpenThoughts conversion retains only simple user/assistant pairs.
                if (len(msgs) != 2 or msgs[0].get("role") != "user"
                        or msgs[1].get("role") != "assistant"):
                    malformed += 1
                    continue

                ids, labels = build_example(
                    msgs[0].get("content", ""),
                    msgs[1].get("content", ""),
                    max_len=MAX_LEN + 1,
                )
                # Do not silently truncate an answer: skip overlength examples,
                # matching the intent of the original preparation script.
                if len(ids) > MAX_LEN:
                    too_long += 1
                    continue
                if len(ids) < 2:
                    malformed += 1
                    continue

                row = kept
                ids_arr[row, :len(ids)] = ids
                mask_arr[row, :len(labels)] = np.asarray(
                    [label != IGNORE for label in labels], dtype=np.uint8
                )
                kept += 1
            except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
                malformed += 1

            now = time.time()
            if total % PROGRESS_EVERY == 0 or now - last_report >= 10:
                elapsed = max(now - start_time, 1e-6)
                rate = total / elapsed
                print(
                    f"Read {total:,}/{capacity:,} | kept {kept:,} | "
                    f"too long {too_long:,} | skipped {malformed:,} | "
                    f"{rate:.1f} records/s | {elapsed/60:.1f} min",
                    flush=True,
                )
                last_report = now

    ids_arr.flush()
    mask_arr.flush()
    del ids_arr, mask_arr

    if kept == 0:
        raise ValueError("No usable examples were produced. Check the JSONL message format.")

    # Record the number of valid rows. The arrays are sized to input line count;
    # train_sft_modified.py reads only the first valid_rows rows.
    lengths = np.zeros(kept, dtype=np.int32)
    assistant_tokens = 0
    contains_think = False
    contains_end_think = False
    ids_read = np.load(ids_path, mmap_mode="r")
    mask_read = np.load(mask_path, mmap_mode="r")
    for start in range(0, kept, 4096):
        end = min(kept, start + 4096)
        block = ids_read[start:end]
        lengths[start:end] = (block != PAD).sum(axis=1)
        assistant_tokens += int(mask_read[start:end].sum())
        contains_think |= bool((block == 3).any())
        contains_end_think |= bool((block == 4).any())
    del ids_read, mask_read

    meta = {
        "input_path": IN_PATH,
        "input_rows": total,
        "valid_rows": kept,
        "array_capacity": capacity,
        "max_len": MAX_LEN,
        "too_long": too_long,
        "malformed_or_non_pair": malformed,
        "median_length": int(np.median(lengths)),
        "mean_assistant_tokens": round(assistant_tokens / kept, 2),
        "contains_think_token_id_3": contains_think,
        "contains_end_think_token_id_4": contains_end_think,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - start_time
    print("\nPREPARATION COMPLETE", flush=True)
    print(f"Kept {kept:,}/{total:,} ({kept/total:.1%})", flush=True)
    print(f"Too long: {too_long:,} | malformed/non-pair: {malformed:,}", flush=True)
    print(f"Median length: {meta['median_length']} tokens", flush=True)
    print(f"Mean assistant target tokens/example: {meta['mean_assistant_tokens']}", flush=True)
    print(f"Contains <think>: {contains_think} | </think>: {contains_end_think}", flush=True)
    print(f"Output directory: {OUT_DIR} | elapsed: {elapsed/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

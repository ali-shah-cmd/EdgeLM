"""Prepare OpenThoughts-114k for EdgeLM SFT.

- Uses the model's 2,048-token context window by default.
- Keeps examples that fit in one sequence.
- Splits longer assistant responses into continuation chunks instead of discarding them.
- Writes fixed-width raw binary arrays so the output can grow without reserving
  several GB of unused space in advance.

Run from the project root:
    python prep_openthought_2048.py
Optional:
    python prep_openthought_2048.py --max_len 2048
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/openthoughts_114k.jsonl")
    p.add_argument("--output", default="data/sft_ot_2048")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--max_prompt_tokens", type=int, default=512)
    p.add_argument("--continuation_prompt_tokens", type=int, default=256)
    p.add_argument("--context_tokens", type=int, default=512)
    p.add_argument("--progress_every", type=int, default=500)
    p.add_argument("--write_batch_rows", type=int, default=128)
    return p.parse_args()


def count_lines(path):
    count = 0
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            count += chunk.count(b"\n")
        f.seek(0, os.SEEK_END)
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                count += 1
    return count


def main():
    args = parse_args()
    if args.max_len < 128:
        raise ValueError("--max_len should be at least 128")
    for name in ("max_prompt_tokens", "continuation_prompt_tokens", "context_tokens",
                 "progress_every", "write_batch_rows"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name} must be positive")

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input JSONL not found: {args.input}")
    if not os.path.isfile(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id("<eos>")
    pad_id = tok.token_to_id("<pad>")
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must contain <eos> and <pad>")

    vocab_size = tok.get_vocab_size()
    if vocab_size > 65536:
        raise ValueError(f"Vocabulary size {vocab_size} exceeds uint16 token storage")
    if max(eos_id, pad_id) >= 65536:
        raise ValueError("Special token IDs do not fit uint16")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_path = out_dir / "ids.bin"
    mask_path = out_dir / "mask.bin"
    meta_path = out_dir / "meta.json"

    print(f"Input: {args.input}", flush=True)
    print("Counting JSONL records...", flush=True)
    total_records = count_lines(args.input)
    print(f"Found {total_records:,} records.", flush=True)
    print(f"Preparing sequences of at most {args.max_len:,} tokens.", flush=True)
    print("Long assistant responses will be split into continuation chunks.", flush=True)

    total = valid_examples = malformed = long_examples = chunk_rows = 0
    rows_buffer = []
    masks_buffer = []
    groups_buffer = []
    started = time.time()
    last_report = started

    def flush_rows(ids_file, mask_file, groups_file):
        nonlocal chunk_rows
        if not rows_buffer:
            return
        ids_file.write(np.asarray(rows_buffer, dtype=np.uint16).tobytes(order="C"))
        mask_file.write(np.asarray(masks_buffer, dtype=np.uint8).tobytes(order="C"))
        groups_file.write(np.asarray(groups_buffer, dtype=np.int32).tobytes(order="C"))
        chunk_rows += len(rows_buffer)
        rows_buffer.clear()
        masks_buffer.clear()
        groups_buffer.clear()

    def add_row(ids_file, mask_file, groups_file, prefix_ids, target_ids, source_group):
        # `prefix_ids` are context only. Loss is applied only to target_ids.
        seq = prefix_ids + target_ids
        if not target_ids or len(seq) > args.max_len:
            raise ValueError("Internal chunking error: empty target or sequence too long")
        row = np.full(args.max_len, pad_id, dtype=np.uint16)
        mask = np.zeros(args.max_len, dtype=np.uint8)
        row[:len(seq)] = seq
        mask[len(prefix_ids):len(seq)] = 1
        rows_buffer.append(row)
        masks_buffer.append(mask)
        groups_buffer.append(source_group)
        if len(rows_buffer) >= args.write_batch_rows:
            flush_rows(ids_file, mask_file, groups_file)

    groups_path = out_dir / "groups.bin"
    with open(args.input, "r", encoding="utf-8") as source, \
         open(ids_path, "wb") as ids_file, \
         open(mask_path, "wb") as mask_file, \
         open(groups_path, "wb") as groups_file:

        for line in source:
            total += 1
            try:
                record = json.loads(line)
                messages = record.get("messages", [])
                if (len(messages) != 2
                        or messages[0].get("role") != "user"
                        or messages[1].get("role") != "assistant"):
                    malformed += 1
                    continue

                prompt_text = str(messages[0].get("content", "")).strip()
                response_text = str(messages[1].get("content", "")).strip()
                if not prompt_text or not response_text:
                    malformed += 1
                    continue

                prompt_ids = tok.encode(
                    f"User: {prompt_text}\nAssistant:"
                ).ids
                response_ids = tok.encode(" " + response_text).ids + [eos_id]

                # Keep the end of an unusually long prompt, where the actual
                # question/instruction is most likely to be located.
                prompt_first = prompt_ids[-args.max_prompt_tokens:]
                first_prefix = [eos_id] + prompt_first
                first_capacity = args.max_len - len(first_prefix)
                if first_capacity < 1:
                    malformed += 1
                    continue

                if len(first_prefix) + len(response_ids) > args.max_len:
                    long_examples += 1

                # Chunk 1: original user prompt followed by the first response span.
                first_target = response_ids[:first_capacity]
                add_row(ids_file, mask_file, groups_file, first_prefix, first_target, total)
                start = len(first_target)

                # Later chunks: prompt tail + previous assistant context + only
                # the next, not-yet-trained response tokens.
                while start < len(response_ids):
                    prompt_context = prompt_ids[-args.continuation_prompt_tokens:]
                    answer_context = response_ids[max(0, start - args.context_tokens):start]
                    continuation_prefix = [eos_id] + prompt_context + answer_context
                    capacity = args.max_len - len(continuation_prefix)
                    if capacity < 1:
                        # Defensive fallback: trim answer context first.
                        answer_context = answer_context[-max(1, args.max_len // 4):]
                        continuation_prefix = [eos_id] + prompt_context + answer_context
                        capacity = args.max_len - len(continuation_prefix)
                    if capacity < 1:
                        raise ValueError("Continuation prefix leaves no room for target tokens")
                    target = response_ids[start:start + capacity]
                    add_row(ids_file, mask_file, groups_file, continuation_prefix, target, total)
                    start += len(target)

                valid_examples += 1

            except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as exc:
                malformed += 1

            now = time.time()
            if total % args.progress_every == 0 or now - last_report >= 10:
                elapsed = max(now - started, 1e-6)
                print(
                    f"Read {total:,}/{total_records:,} | source examples {valid_examples:,} | "
                    f"sequence rows written {chunk_rows + len(rows_buffer):,} | "
                    f"long examples {long_examples:,} | skipped {malformed:,} | "
                    f"{total / elapsed:.1f} records/s | {elapsed / 60:.1f} min",
                    flush=True,
                )
                last_report = now

        flush_rows(ids_file, mask_file, groups_file)

    if valid_examples == 0 or chunk_rows == 0:
        raise ValueError("No usable examples were prepared. Check the JSONL format.")

    expected_bytes = chunk_rows * args.max_len
    if ids_path.stat().st_size != expected_bytes * np.dtype(np.uint16).itemsize:
        raise RuntimeError("ids.bin size does not match the expected row count")
    if mask_path.stat().st_size != expected_bytes * np.dtype(np.uint8).itemsize:
        raise RuntimeError("mask.bin size does not match the expected row count")
    if groups_path.stat().st_size != chunk_rows * np.dtype(np.int32).itemsize:
        raise RuntimeError("groups.bin size does not match the expected row count")

    meta = {
        "input_path": args.input,
        "tokenizer_path": args.tokenizer,
        "input_records": total,
        "valid_source_examples": valid_examples,
        "sequence_rows": chunk_rows,
        "long_source_examples_split": long_examples,
        "skipped_malformed_or_non_pair": malformed,
        "max_len": args.max_len,
        "pad_id": pad_id,
        "eos_id": eos_id,
        "storage": "raw_memmap",
        "ids_file": "ids.bin",
        "mask_file": "mask.bin",
        "groups_file": "groups.bin",
        "ids_dtype": "uint16",
        "mask_dtype": "uint8",
        "max_prompt_tokens": args.max_prompt_tokens,
        "continuation_prompt_tokens": args.continuation_prompt_tokens,
        "context_tokens": args.context_tokens,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - started
    print("\nPREPARATION COMPLETE", flush=True)
    print(f"Source examples kept: {valid_examples:,}/{total:,}", flush=True)
    print(f"Long examples split: {long_examples:,}", flush=True)
    print(f"Training sequence rows: {chunk_rows:,}", flush=True)
    print(f"Skipped malformed/non-pair: {malformed:,}", flush=True)
    print(f"Sequence length: {args.max_len:,}", flush=True)
    print(f"IDs size: {ids_path.stat().st_size / (1024**3):.2f} GiB", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Elapsed: {elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

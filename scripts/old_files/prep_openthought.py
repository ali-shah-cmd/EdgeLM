import json
import os
import sys

import numpy as np

sys.path.insert(0, "src")
from chat_format import build_example, IGNORE, tok

# ============================================================
# CONFIGURATION
# ============================================================

IN_PATH = "data/raw/openthoughts_114k.jsonl"
OUT_DIR = "data/sft_ot"
MAX_LEN = 1024
PAD = tok.token_to_id("<pad>")


def main():
    ids_list, mask_list = [], []
    total = kept = 0

    with open(IN_PATH, encoding="utf-8") as f:
        for line in f:
            total += 1
            msgs = json.loads(line)["messages"]

            # OpenThoughts is single-turn: one question, one answer
            if (len(msgs) != 2 or msgs[0]["role"] != "user"
                    or msgs[1]["role"] != "assistant"):
                continue

            # huge max_len = no cutting; we SKIP too-long examples instead
            ids, labels = build_example(
                msgs[0]["content"], msgs[1]["content"], max_len=10**9
            )
            if len(ids) > MAX_LEN:
                continue

            ids_list.append(ids)
            mask_list.append([l != IGNORE for l in labels])
            kept += 1

            if total % 10000 == 0:
                print(f"{total:,} read, {kept:,} kept", flush=True)

    n = len(ids_list)
    ids_arr = np.full((n, MAX_LEN), PAD, dtype=np.uint16)
    mask_arr = np.zeros((n, MAX_LEN), dtype=np.uint8)
    for i, (ids, mask) in enumerate(zip(ids_list, mask_list)):
        ids_arr[i, :len(ids)] = ids
        mask_arr[i, :len(mask)] = mask

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(f"{OUT_DIR}/ids.npy", ids_arr)
    np.save(f"{OUT_DIR}/mask.npy", mask_arr)

    lens = (ids_arr != PAD).sum(1)
    print(f"\nKept {kept:,} of {total:,} ({kept / total:.1%})")
    print(f"Median length {int(np.median(lens))} tokens, "
          f"trained tokens per example {mask_arr.sum() / n:.0f}")
    print("Contains <think> (id 3):", bool((ids_arr == 3).any()))
    print("Contains </think> (id 4):", bool((ids_arr == 4).any()))


if __name__ == "__main__":
    main()
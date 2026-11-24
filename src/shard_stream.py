"""
Reads tokenized shards (data/shards/shard_00000.bin, shard_00001.bin, ...)
one after another, and hands out training windows of `seq` tokens.

- Each shard is a flat uint16 file written by scripts/stream_prep.py.
- Inside a shard the windows are visited in a shuffled order
  (the shuffle is fixed by seed + shard number, so it can be repeated on resume).
- The position is just two numbers: (shard_idx, chunk_pos). They are saved in
  every checkpoint, so a resumed run continues exactly where it stopped.
- If the next shard is not there yet, it waits for stream_prep.py to finish it.
- delete_consumed() removes shards that are fully used. Call it only AFTER a
  checkpoint that already points past them has been saved.
"""

import json
import os
import time

import numpy as np


class ShardStream:

    def __init__(self, shard_dir, seq, seed,
                 state_path="data/state.json", poll_seconds=30):
        self.shard_dir = shard_dir
        self.seq = seq
        self.seed = seed
        self.state_path = state_path      # written by stream_prep.py
        self.poll_seconds = poll_seconds

        self.shard_idx = 0                # which shard we are reading
        self.chunk_pos = 0                # how many windows of it are used

        self._loaded_idx = None
        self._data = None
        self._order = None

    # ---------- helpers ----------

    def shard_path(self, idx):
        return os.path.join(self.shard_dir, f"shard_{idx:05d}.bin")

    def count_ready(self):
        if not os.path.isdir(self.shard_dir):
            return 0
        return sum(n.startswith("shard_") and n.endswith(".bin")
                   for n in os.listdir(self.shard_dir))

    def _files_produced(self):
        # How many parquet files stream_prep.py has finished so far.
        try:
            with open(self.state_path) as f:
                return int(json.load(f)["next_file"])
        except (OSError, ValueError, KeyError):
            return 0

    # ---------- loading ----------

    def _load(self, idx):
        path = self.shard_path(idx)
        told = False

        while not os.path.exists(path):
            if idx < self._files_produced():
                raise RuntimeError(
                    f"{path} was already produced but is gone (deleted after "
                    "being used). Resume from the *_latest.pt checkpoint, "
                    "not from an older one."
                )
            if not told:
                print(f"Waiting for {path} (is stream_prep.py running?)",
                      flush=True)
                told = True
            time.sleep(self.poll_seconds)

        data = np.memmap(path, dtype=np.uint16, mode="r")
        n_chunks = (len(data) - 1) // self.seq   # +1: last window needs a target
        if n_chunks <= 0:
            raise RuntimeError(f"{path} is too small for seq={self.seq}.")

        # Same shard + same seed -> same shuffle, which makes resume exact.
        order = np.random.default_rng([self.seed, idx]).permutation(n_chunks)

        self._data = data
        self._order = order
        self._loaded_idx = idx

    # ---------- main call ----------

    def next_window(self):
        """Returns (array, start). Window = array[start : start + seq + 1]."""
        if self._loaded_idx != self.shard_idx:
            self._load(self.shard_idx)

        data = self._data
        start = int(self._order[self.chunk_pos]) * self.seq
        self.chunk_pos += 1

        if self.chunk_pos >= len(self._order):
            # Shard finished: move on, and let go of the memory map so the
            # file can be deleted (Windows cannot delete a mapped file).
            self.shard_idx += 1
            self.chunk_pos = 0
            self._data = None
            self._order = None
            self._loaded_idx = None

        return data, start

    # ---------- checkpoint support ----------

    def state_dict(self):
        return {"shard_idx": self.shard_idx, "chunk_pos": self.chunk_pos}

    def load_state_dict(self, state):
        self.shard_idx = int(state["shard_idx"])
        self.chunk_pos = int(state["chunk_pos"])
        self._data = None
        self._order = None
        self._loaded_idx = None

    # ---------- cleanup ----------

    def delete_consumed(self):
        """Delete every shard before the current one. Returns how many."""
        deleted = 0
        if not os.path.isdir(self.shard_dir):
            return deleted
        for name in os.listdir(self.shard_dir):
            if not (name.startswith("shard_") and name.endswith(".bin")):
                continue
            idx = int(name[len("shard_"):-len(".bin")])
            if idx < self.shard_idx:
                try:
                    os.remove(os.path.join(self.shard_dir, name))
                    deleted += 1
                except OSError as e:
                    print(f"Could not delete {name} yet ({e}); will retry.",
                          flush=True)
        return deleted

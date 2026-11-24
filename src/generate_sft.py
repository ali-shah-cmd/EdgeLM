
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import Config, SLM


# ============================================================
# SETTINGS
# ============================================================

CKPT_PATH = "checkpoints/reasoning_cont_best_weights.pt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"

prompt = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "User: What is 2+2?\nAssistant:"
)

n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 150

temperature = 0.7
top_p = 0.9
repetition_penalty = 1.05

# ============================================================
# LOAD MODEL
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading checkpoint: {CKPT_PATH}")

ckpt = torch.load(
    CKPT_PATH,
    map_location="cpu",
    weights_only=False
)

cfg = Config(**ckpt["cfg"])

model = SLM(cfg)
model.load_state_dict(ckpt["model"])
model.to(device)
model.eval()

print(f"Device: {device}")
print(f"Checkpoint step: {ckpt.get('step', 'unknown')}")
print(f"Validation loss: {ckpt.get('val_loss', 'not stored')}")
print(f"Maximum context: {cfg.max_seq}")


# ============================================================
# LOAD TOKENIZER
# ============================================================

tok = Tokenizer.from_file(TOKENIZER_PATH)

eos_id = tok.token_to_id("<eos>")

if eos_id is None:
    raise ValueError("Tokenizer does not contain the <eos> token!")

print(f"EOS token ID: {eos_id}")


# ============================================================
# PREPARE PROMPT
# ============================================================

ids = [eos_id] + tok.encode(prompt).ids

if len(ids) > cfg.max_seq:
    ids = [eos_id] + ids[-(cfg.max_seq - 1):]

x = torch.tensor([ids], dtype=torch.long, device=device)

prompt_len = x.shape[1]


# ============================================================
# GENERATION
# ============================================================

generated_ids = []

with torch.inference_mode():

    for step in range(n_new):

        input_ids = x[:, -cfg.max_seq:]

        logits = model(input_ids)[:, -1, :]

        # Repetition penalty: generated tokens only
        if repetition_penalty != 1.0 and generated_ids:

            for token_id in set(generated_ids):

                if token_id == eos_id:
                    continue

                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty

        # Temperature
        logits = logits / temperature

        # Top-p sampling
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True
        )

        probs = F.softmax(sorted_logits, dim=-1)

        cumulative_probs = torch.cumsum(probs, dim=-1)

        remove = cumulative_probs - probs > top_p

        sorted_logits[remove] = float("-inf")

        probs = F.softmax(sorted_logits, dim=-1)

        next_index = torch.multinomial(probs, num_samples=1)

        next_token = sorted_indices.gather(-1, next_index)

        next_id = next_token.item()

        # Diagnostic: model immediately predicts EOS
        if step == 0 and next_id == eos_id:
            print("\nWARNING: Model predicted EOS immediately.")
            print("Top 5 predicted tokens:")

            top_values, top_ids = torch.topk(logits[0], 5)

            for value, token_id in zip(top_values.tolist(), top_ids.tolist()):
                print(
                    token_id,
                    repr(tok.decode([token_id])),
                    f"logit={value:.3f}"
                )

            break

        # Stop on EOS
        if next_id == eos_id:
            break

        generated_ids.append(next_id)

        x = torch.cat([x, next_token], dim=1)


# ============================================================
# OUTPUT
# ============================================================

generated = tok.decode(
    generated_ids,
    skip_special_tokens=True
)

print("\n" + "=" * 50)
print("PROMPT:")
print(prompt)

print("\nGENERATED RESPONSE:")
print(generated if generated else "[EMPTY RESPONSE]")

print("=" * 50)
print(f"Generated tokens: {len(generated_ids)}")

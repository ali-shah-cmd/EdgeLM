import torch
from tokenizers import Tokenizer
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import Config, SLM

CKPT_PATH = "checkpoints/ctx8k_latest.pt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
print("Device:", device)

# Load checkpoint and model
ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

model = SLM(Config(**ckpt["cfg"]))
model.load_state_dict(ckpt["model"])
model.to(device).eval()

print("Checkpoint step:", ckpt.get("step", "unknown"))

# Test forward pass
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
encoded = tokenizer.encode("The history of Pakistan").ids

x = torch.tensor([encoded], dtype=torch.long, device=device)

with torch.inference_mode():
    output = model(x)

print("Input shape:", tuple(x.shape))
print("Forward output type:", type(output).__name__)

if isinstance(output, torch.Tensor):
    print("Forward output shape:", tuple(output.shape))
    print("Output is logits [batch, sequence, vocab]:",
          output.ndim == 3 and output.shape[:2] == x.shape)
else:
    print("Output is not a tensor. Inspect its structure:")
    print(output)

# Test tokenizer decoding
decoded = tokenizer.decode(encoded)
print("Decoded text:", repr(decoded))
print("Tokenizer encode/decode test passed:", bool(decoded))
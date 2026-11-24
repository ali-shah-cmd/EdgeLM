import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import Config, SLM

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("checkpoints/reasoning_cont_best_weights.pt", map_location="cpu")
cfg = Config(**ckpt["cfg"])
model = SLM(cfg)
model.load_state_dict(ckpt["model"])
model.to(device).eval()

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
eos_id = tok.token_to_id("<eos>")


@torch.inference_mode()
def score(prompt, answer):
    """Total log-probability the model assigns to `answer` after `prompt`."""
    p = [eos_id] + tok.encode(prompt).ids
    a = tok.encode(answer).ids
    x = torch.tensor([p + a], device=device)
    logp = F.log_softmax(model(x)[0, :-1], dim=-1)
    tgt = x[0, 1:]
    lp = logp[torch.arange(len(tgt)), tgt]
    return lp[len(p) - 1:].sum().item()


prompt = "Question: What is the capital city of France?\nAnswer:"
candidates = [" Paris", " Champagne", " London", " Berlin", " Madrid", " Rome"]

results = sorted(((score(prompt, c), c) for c in candidates), reverse=True)
for s, c in results:
    print(f"{c:12s} {s:8.2f}")
import torch

paths = [
    "checkpoints/reasoning_cont_best_weights.pt",   # before SFT
    "checkpoints/sft_2048_best.pt",         # after SFT (edit this name)
]
for p in paths:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    counts = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point():
            counts[str(v.dtype)] = counts.get(str(v.dtype), 0) + v.numel()
    print(p, counts)
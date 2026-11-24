import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
L = 2048
D = "data/sft_ot_2048"      # <- edit: folder with ids.bin and mask.bin

ids  = np.memmap(f"{D}/ids.bin",  dtype=np.uint16, mode="r").reshape(-1, L)
mask = np.memmap(f"{D}/mask.bin", dtype=np.uint8,  mode="r").reshape(-1, L)

for r in range(3):
    row = ids[r].astype(int).tolist()
    m = mask[r]
    first = int(np.argmax(m)) if m.any() else -1
    print("=" * 60)
    print("ROW", r, "| first trained position:", first)
    print("PROMPT PART:", repr(tok.decode(row[:first], skip_special_tokens=False))[:500])
    print("TRAINED PART STARTS:", repr(tok.decode(row[first:first + 80], skip_special_tokens=False)))
    print("PROMPT END:", repr(tok.decode(row[first - 60:first], skip_special_tokens=False)))
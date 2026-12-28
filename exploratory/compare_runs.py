import sys, numpy as np, torch
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import score as S
from common import RES, CACHE
torch.set_num_threads(1)
toks = np.load(RES / "text.npz")["check_tokens"][:1]
out = {}
for name in sys.argv[1:]:
    d = CACHE / "cmp" / name
    S._get(name, "step143000", "config.json", d)
    try: S._get(name, "step143000", "model.safetensors", d)
    except S._missing(): S._get(name, "step143000", "pytorch_model.bin", d)
    out[name] = S.score_dir(d, toks, mode="fp32", batch=1)[0].ravel()
    print(name, "mean", out[name].mean(), flush=True)
a, b = out.values()
print("mean |diff|", np.abs(a - b).mean(), "corr", np.corrcoef(a, b)[0, 1], "identical tokens", np.mean(np.abs(a - b) < 1e-4))

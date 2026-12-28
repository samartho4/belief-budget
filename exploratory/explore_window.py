# Exploratory, original runs only: each model's own benefit from distant text (context beyond 64-127 tokens),
# along late training.  benefit = short-context loss - full-context loss, positions >= 128 only.
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
from common import RES
from score import window_path
D, _ = setup()
T = np.load(RES / "text.npz")["test_tokens"]
S, L1 = T.shape; L = L1 - 1
pos = np.tile(np.arange(L), S)
# distance back to the previous occurrence of the same (previous token, token) pair in the sequence
dist = np.full(S * L, -1)
for s in range(S):
    last = {}
    for i in range(1, L1):
        k = (int(T[s, i - 1]), int(T[s, i]))
        if k in last:
            dist[s * L + i - 1] = i - last[k]
        last[k] = i
keep = (D["doc"] != 37) & (pos >= 128)
groups = {"all": keep, "copy-near(<64)": keep & (dist > 0) & (dist < 64), "copy-far(>=128)": keep & (dist >= 128),
          "noncopy": keep & (dist < 0), "noncopy long-range(410m)": keep & D["lr_nc"]}
print({k: int(v.sum()) for k, v in groups.items()})
import glob, os
for name in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    steps = sorted(int(os.path.basename(f)[4:-4]) for f in glob.glob(str(window_path(name, "test", 0).parent / "step*.npy")))
    for st in steps:
        full = load_loss(name, st)
        short = np.load(window_path(name, "test", st)).reshape(-1).astype(np.float64)
        b = short - full
        print(f"{name:12s} {st:>6}  full {full[keep].mean():.3f} short {short[keep].mean():.3f} | " +
              " ".join(f"{k} {b[g].mean():+.3f}" for k, g in groups.items()))

# Exploratory, original runs only: does late-training change depend on token frequency, and does the
# long-range group still stand out within a frequency band?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
D, _ = setup()
keep = D["doc"] != 37
fr = np.log10(D["freq"] + 1)
edges = np.quantile(fr[keep], np.linspace(0, 1, 6))
fb = np.clip(np.digitize(fr, edges[1:-1]), 0, 4)
lr = D["lr_nc"]; cp = D["kind"] == "copy"
for name, a, b in [("pythia-70m", 64000, 143000), ("pythia-160m", 64000, 143000), ("pythia-31m", 64000, 143000),
                   ("pythia-410m", 64000, 143000)]:
    d = load_loss(name, b) - load_loss(name, a)
    print(name, f"{a}->{b}")
    for q in range(5):
        g = keep & (fb == q)
        x, y, z = d[g & lr], d[g & ~lr & ~cp], d[g & cp]
        print(f"  freq quintile {q}: long-range {x.mean():+.3f} (n={len(x)})  other {y.mean():+.3f} (n={len(y)})  copy {z.mean():+.3f} (n={len(z)})")

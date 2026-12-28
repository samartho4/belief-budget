# Exploratory, original runs only: where in the 1024-token window does late-training change happen?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from analyse import load_loss, build
D = build()
L = 1023
pos = np.tile(np.arange(L), len(D["u"]) // L)
keep = D["doc"] != 37
bins = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512), (512, 1023)]
print("position bins:", bins)
for name, a, b in [("pythia-14m", 64000, 143000), ("pythia-31m", 64000, 143000), ("pythia-70m", 64000, 143000),
                   ("pythia-160m", 64000, 143000), ("pythia-160m", 100000, 143000), ("pythia-70m", 64000, 100000),
                   ("pythia-410m", 64000, 143000)]:
    d = load_loss(name, b) - load_loss(name, a)
    row = " ".join(f"{d[(pos >= lo) & (pos < hi) & keep].mean():+.3f}" for lo, hi in bins)
    print(f"{name:12s} {a:>6}->{b:<6} all {d[keep].mean():+.3f} | {row}")

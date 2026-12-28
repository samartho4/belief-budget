import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
D, _ = setup()
keep = D["doc"] != 37
dom = D["domain"]
names = sorted(set(dom[keep].tolist()))
pairs = [("pythia-70m", 64000, 143000), ("pythia-160m", 64000, 143000), ("pythia-160m", 100000, 143000), ("pythia-31m", 64000, 143000), ("pythia-410m", 64000, 143000)]
ds = {p: load_loss(p[0], p[2]) - load_loss(p[0], p[1]) for p in pairs}
print(f"{'domain':24s} {'n':>6} {'docs':>4} " + " ".join(f"{p[0][7:]}:{p[1]//1000}-{p[2]//1000}k".rjust(16) for p in pairs))
for n in names:
    g = keep & (dom == n)
    nd = len(set(D["doc"][g].tolist()))
    print(f"{str(n)[:24]:24s} {int(g.sum()):>6} {nd:>4} " + " ".join(f"{ds[p][g].mean():+16.3f}" for p in pairs))

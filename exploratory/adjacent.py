# Is the last checkpoint special, or does every 1,000-step gap renew the same share?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
D, _ = setup(); m = D["m"]
def c(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
for n in ["pythia-14m", "pythia-31m"]:
    st = [120000, 133000, 138000, 141000, 142000, 143000]
    dd = {s: (load_loss(n, s) - load_loss(n + "-seed1", s))[m] for s in st}
    print(n, "adjacent pairs:", " ".join(f"{a//1000}k-{b//1000}k:{c(dd[a], dd[b]):.3f}" for a, b in zip(st[:-1], st[1:])))
    print("   all vs 142k:", " ".join(f"{s//1000}k:{c(dd[s], dd[142000]):.3f}" for s in st if s != 142000))
    # within-run change between adjacent checkpoints, each run, as share of the run difference
    for r in [n, n + "-seed1"]:
        ch = (load_loss(r, 143000) - load_loss(r, 142000))[m]; ch2 = (load_loss(r, 142000) - load_loss(r, 141000))[m]
        print(f"   {r}: var of change 142k->143k {np.var(ch):.4f}, 141k->142k {np.var(ch2):.4f}, mean change {ch.mean():+.4f} / {ch2.mean():+.4f}")

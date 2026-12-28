# Exploratory: which kinds of tokens carry the run-to-run disagreement, and which turn over fastest?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
from common import scored_steps
import tokens as TK
D, _ = setup()
base = D["m"] & (D["doc"] != 37)
kind = D["kind"]
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
for n in ["pythia-14m", "pythia-31m", "pythia-410m"]:
    st = sorted(set(scored_steps(n, "test")) & set(scored_steps(n + "-seed1", "test")))
    dd = {s: load_loss(n, s) - load_loss(n + "-seed1", s) for s in st}
    fin = dd[143000]
    tot = np.var(fin[base]) / 2
    print(f"\n{n}: disagreement per token (all) {tot:.3f}")
    print(f"  {'kind':9s} {'share':>6} {'disagr':>7} {'P(16k)':>7} {'P(64k)':>7}")
    for k in TK.KINDS:
        g = base & (kind == k)
        if g.sum() < 300: continue
        x = fin[g] - fin[base].mean()
        print(f"  {k:9s} {g.mean() / base.mean():6.3f} {np.mean(x ** 2) / 2:7.3f} {corr(dd[16000][g], fin[g]):7.3f} {corr(dd[64000][g], fin[g]):7.3f}")

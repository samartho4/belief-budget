# Do the late slumps of different 160m runs hit the same tokens?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
D, _ = setup(); m = D["m"] & (D["doc"] != 37)
def c(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
ch = {}
for r in ["pythia-160m", "pythia-160m-seed1", "pythia-160m-weight-seed1"]:
    ch[r] = (load_loss(r, 143000) - load_loss(r, 100000))[m]
    print(r, "mean change 100k->143k", round(float(ch[r].mean()), 4), "sd", round(float(ch[r].std()), 3))
rs = list(ch)
for i in range(3):
    for j in range(i + 1, 3):
        print("  corr of changes", rs[i][12:] or "orig", rs[j][12:], round(c(ch[rs[i]], ch[rs[j]]), 3))
# compare with a non-slump period for the same runs: 64k->100k
ch2 = {r: (load_loss(r, 100000) - load_loss(r, 64000))[m] for r in ["pythia-160m", "pythia-160m-seed1"]}
print("non-slump 64k->100k: means", {r: round(float(v.mean()), 4) for r, v in ch2.items()}, "corr", round(c(*ch2.values()), 3))
# what kind of tokens: mean change by kind for the slump
for r in rs:
    print(r, {k: round(float(ch[r][D["kind"][m] == k].mean()), 3) for k in ["copy", "number", "piece", "name", "function", "word", "symbol"]})

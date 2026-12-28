# Do two runs change on the same tokens over the same stretch of training?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, itertools
from phase3 import setup
from analyse import load_loss
D, _ = setup(); m = D["m"] & (D["doc"] != 37)
def c(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
runs = ["pythia-160m", "pythia-160m-weight-seed1", "pythia-160m-seed1"]
for a_, b_ in [(64000, 100000), (100000, 143000), (64000, 143000)]:
    ch = {r: (load_loss(r, b_) - load_loss(r, a_))[m] for r in runs}
    print(f"{a_//1000}k->{b_//1000}k means", {r[12:] or 'orig': round(float(v.mean()), 3) for r, v in ch.items()},
          " corr:", "  ".join(f"{x[12:] or 'orig'}-{y[12:]} {c(ch[x], ch[y]):+.3f}" for x, y in itertools.combinations(runs, 2)))
# data-seed1 too over 64k->143k
ch = {r: (load_loss(r, 143000) - load_loss(r, 64000))[m] for r in runs + ["pythia-160m-data-seed1"]}
print("64k->143k with data-seed1:", "  ".join(f"{x[12:] or 'orig'}-{y[12:]} {c(ch[x], ch[y]):+.3f}" for x, y in itertools.combinations(ch, 2)))

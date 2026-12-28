# Do runs that (may) share the data order share their quirks? quirk = a run's per-token loss minus the mean of all runs
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, itertools
from phase3 import setup
from analyse import load_loss
D, _ = setup(); m = D["m"] & (D["doc"] != 37)
def c(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
runs = ["pythia-160m", "pythia-160m-weight-seed1", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-seed1", "pythia-160m-seed2"]
Y = {r: load_loss(r, 143000)[m] for r in runs}
for r in runs: Y[r] = Y[r] - Y[r].mean()
mean = np.mean([Y[r] for r in runs], 0)
Q = {r: Y[r] - mean for r in runs}
print("quirk correlations at the end (each run minus the six-run mean):")
for a, b in itertools.combinations(runs, 2):
    print(f"  {a[12:] or 'orig':13s} {b[12:]:13s} {c(Q[a], Q[b]):+.3f}")
# leave-two-out version: compare a and b each against the mean of the OTHER four runs (no shared mean term)
print("against the mean of the other four runs:")
for a, b in itertools.combinations(runs, 2):
    others = [r for r in runs if r not in (a, b)]
    mo = np.mean([Y[r] for r in others], 0)
    print(f"  {a[12:] or 'orig':13s} {b[12:]:13s} {c(Y[a] - mo, Y[b] - mo):+.3f}")

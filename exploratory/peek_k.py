import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, itertools
from phase3 import setup
from analyse import load_loss
from common import scored_steps
D, _ = setup(); m = D["m"]
runs = [r for r in ["pythia-160m", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1",
                    "pythia-160m-seed1", "pythia-160m-seed2"] if 143000 in scored_steps(r, "test")]
Y = {r: load_loss(r, 143000)[m] for r in runs}
start = {r: ("orig" if ("seed1" not in r and "seed2" not in r) or "data-seed" in r or "weight-seed" in r else r) for r in runs}
for a, b in itertools.combinations(runs, 2):
    d = np.var(Y[a] - Y[b]) / 2
    print(f"{a[12:] or 'orig':14s} {b[12:]:14s} {'same' if start[a] == start[b] else 'other'} start  disagreement {d:.3f}")
print({r: round(float(Y[r].mean()), 3) for r in runs})

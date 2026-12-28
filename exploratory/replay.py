import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, itertools
from phase3 import setup
from analyse import load_loss
from common import scored_steps
D, _ = setup(); m = D["m"]
runs = ["pythia-160m", "pythia-160m-weight-seed1", "pythia-160m-seed1", "pythia-160m-data-seed1"]
for st in [64000, 100000, 143000]:
    have = [r for r in runs if st in scored_steps(r, "test")]
    Y = {r: load_loss(r, st)[m] for r in have}
    row = "  ".join(f"{a[12:] or 'orig'}-{b[12:] or 'orig'} {np.var(Y[a] - Y[b]) / 2:.3f}" for a, b in itertools.combinations(have, 2))
    print(st, {r[12:] or 'orig': round(float(Y[r].mean()), 3) for r in have}, "|", row)

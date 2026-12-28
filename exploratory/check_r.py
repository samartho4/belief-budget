# Spot-check of the review's point: without a shared checkpoint, does the size step point the right way?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
D, _ = setup(); m = D["m"] & (D["doc"] != 37); CAP = 20
L = lambda r, s: np.minimum(load_loss(r, s), CAP)[m]
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
for tgt in ["pythia-410m", "pythia-410m-seed1"]:
    y = L(tgt, 143000)
    for fit_runs, base_run in [(("pythia-70m", "pythia-160m"), "pythia-160m-seed1"), (("pythia-70m-seed1", "pythia-160m-seed1"), "pythia-160m")]:
        step = L(fit_runs[1], 100000) - L(fit_runs[0], 64000)     # predictor from one family of runs
        gain = y - L(base_run, 100000)                              # outcome against a run that shares nothing
        print(f"{tgt:18s} size step from {fit_runs[1]:18s} vs baseline {base_run:18s}: corr {-corr(step, gain):+.3f}")

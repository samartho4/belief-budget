# Exploratory: is the run-to-run per-token difference at the end the same size as what one run changes by late?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from analyse import load_loss, build
D = build()
m = D["doc"] != 37
def v(x): x = x[m]; return float(((x - x.mean()) ** 2).mean())
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    A = {s: load_loss(n, s) for s in [64000, 100000, 143000]}
    B = {s: load_loss(n + "-seed1", s) for s in [64000, 100000, 143000] if s != 100000 or n in ("pythia-14m", "pythia-31m")}
    between = v(A[143000] - B[143000]) / 2
    within_A = v(A[143000] - A[100000]) / 2
    within_A64 = v(A[143000] - A[64000]) / 2
    row = f"{n:12s} between-runs/2 {between:.4f}  within A 100k->143k /2 {within_A:.4f}  within A 64k->143k /2 {within_A64:.4f}"
    if 100000 in B:
        row += f"  within B 100k->143k /2 {v(B[143000] - B[100000]) / 2:.4f}"
    print(row)
r = load_loss("pythia-410m", 120000)
print("410m within 120k->143k /2", round(v(load_loss("pythia-410m", 143000) - r) / 2, 4), " 100k->120k /2", round(v(r - load_loss("pythia-410m", 100000)) / 2, 4))

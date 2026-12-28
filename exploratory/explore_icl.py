# Exploratory, original runs only: does use of earlier text fade late in small models' training?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from common import *
from analyse import load_loss
from common import scored_steps
import rules as R
D, idx50 = setup()
doc = D["doc"]; print("doc37 tokens", int((doc == 37).sum()))
keep = doc != 37
kind = D["kind"]; lrnc = D["lr_nc"]
groups = {"copy": (kind == "copy") & keep, "long-range": lrnc & keep, "rest": (kind != "copy") & (~lrnc) & keep}
for n, g in groups.items(): print(n, int(g.sum()))
for name in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]:
    print("\n" + name)
    for s in scored_steps(name, "test"):
        y = load_loss(name, s)
        lf = R.learned_first(D["traj"], y.mean(), np.ones_like(y))[0]
        row = f"{s:>6} mean {y.mean():.3f} "
        for n, g in groups.items():
            dep = "" if lf is None else f"dep {np.mean((y - lf)[g]):+.3f}"
            row += f"| {n} {y[g].mean():.3f} {dep} "
        print(row)
print("\n410m path")
for i, s in enumerate(D["steps"]):
    y = D["traj"][i]
    print(f"{s:>6} mean {y.mean():.3f} " + " ".join(f"| {n} {y[g].mean():.3f}" for n, g in groups.items()))

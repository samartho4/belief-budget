# Exploratory (J is frozen; this only looks at curves): persistence of the run-to-run difference.
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from analyse import load_loss, build
from common import scored_steps
D = build()
m = (D["doc"] != 37)
def c(a, b): a, b = a[m] - a[m].mean(), b[m] - b[m].mean(); return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))
for n in ["pythia-14m", "pythia-31m", "pythia-410m"]:
    st = sorted(set(scored_steps(n, "test")) & set(scored_steps(n + "-seed1", "test")))
    dd = {s: load_loss(n, s) - load_loss(n + "-seed1", s) for s in st}
    fin = dd[143000]
    print(n, " ".join(f"{s}:{c(dd[s], fin):.2f}(v{np.var(dd[s][m])/2:.2f})" for s in st))

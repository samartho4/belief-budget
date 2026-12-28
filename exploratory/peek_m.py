import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
from common import scored_steps
D, _ = setup(); m = D["m"]
def c(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
for n in sys.argv[1:]:
    st = sorted(set(scored_steps(n, "test")) & set(scored_steps(n + "-seed1", "test")))
    dd = {s: (load_loss(n, s) - load_loss(n + "-seed1", s))[m] for s in st if s >= 64000}
    fin = dd[143000]
    print(n, " ".join(f"{s}:{c(dd[s], fin):.3f}" for s in sorted(dd)), "| disagreement at end", round(float(np.var(fin) / 2), 3))
    late = [s for s in [138000, 141000, 142000, 143000] if s in dd]
    if len(late) == 4:
        avgA = np.mean([load_loss(n, s)[m] for s in late], 0); avgB = np.mean([load_loss(n + "-seed1", s)[m] for s in late], 0)
        print("   averaged over last four checkpoints: disagreement", round(float(np.var(avgA - avgB) / 2), 3))

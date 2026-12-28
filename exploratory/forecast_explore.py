# Exploratory, after Addendum R failed: does any simple shrinkage or slope estimate give positive skill?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
from common import scored_steps
D, _ = setup(); m = D["m"] & (D["doc"] != 37); CAP = 20
y = np.minimum(load_loss("pythia-410m", 143000), CAP)[m]
y2 = np.minimum(load_loss("pythia-410m-seed1", 143000), CAP)[m]
base = np.mean([np.minimum(load_loss(r, 100000), CAP)[m] for r in ["pythia-160m", "pythia-160m-seed1"]], 0)
def skill(f, t):
    b = base + (t.mean() - base.mean()); f = f + (t.mean() - f.mean())
    return 1 - ((f - t) ** 2).sum() / ((b - t) ** 2).sum()
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
# slope from the 160m's own trajectory (both runs): 16k -> 100k
s160 = np.mean([(np.minimum(load_loss(r, 100000), CAP) - np.minimum(load_loss(r, 16000), CAP))[m] for r in ["pythia-160m", "pythia-160m-seed1"]], 0)
dL160 = np.mean([load_loss(r, 100000).mean() - load_loss(r, 16000).mean() for r in ["pythia-160m", "pythia-160m-seed1"]])
# slope across sizes at the end: 70m (best) -> 160m (best), both runs
s_size = np.mean([(np.minimum(load_loss(a, 100000), CAP) - np.minimum(load_loss(b, 64000), CAP))[m] for a, b in [("pythia-160m", "pythia-70m"), ("pythia-160m-seed1", "pythia-70m-seed1")]], 0)
dLsize = np.mean([load_loss(a, 100000).mean() - load_loss(b, 64000).mean() for a, b in [("pythia-160m", "pythia-70m"), ("pythia-160m-seed1", "pythia-70m-seed1")]])
Lt = load_loss("pythia-410m", 143000).mean(); L0 = np.mean([load_loss(r, 100000).mean() for r in ["pythia-160m", "pythia-160m-seed1"]])
for name, slope, dl in [("160m own training", s160, dL160), ("70m -> 160m", s_size, dLsize)]:
    inc = slope / dl * (Lt - L0)
    print(f"{name}: corr(inc, actual) {corr(inc, y - base):.3f} / seed1 {corr(inc, y2 - base):.3f}")
    for a in [0.25, 0.5, 1.0]:
        print(f"   shrink {a}: skill {skill(base + a * inc, y):+.3f} / seed1 {skill(base + a * inc, y2):+.3f}")
# what the 410m's own trajectory says (not a small-model forecast; for reference): 410m at 64k -> end
y64 = np.minimum(load_loss("pythia-410m", 64000), CAP)[m]
print("reference, 410m step 64k shifted:", round(skill(y64, y), 3), "| seed-1 410m end:", round(skill(y2, y), 3))

# Exploratory, original runs only: what predicts a token's late-training change?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np
from phase3 import setup
from analyse import load_loss
from common import RES, WIDTH
G = np.load(RES / "grids.npz")
D, _ = setup()
k = list(G["k"])
keep = (D["doc"] != 37)
lf = np.log10(D["freq"] + 1)
def z(x): return (x - x[keep].mean()) / x[keep].std()
for name, a, b in [("pythia-70m", 64000, 143000), ("pythia-160m", 64000, 143000), ("pythia-160m", 100000, 143000),
                   ("pythia-31m", 64000, 143000), ("pythia-14m", 64000, 143000)]:
    ya, yb = load_loss(name, a), load_loss(name, b)
    d = yb - ya
    dem = G["code"][k.index(WIDTH[name])].astype(np.float64) - D["ref_final"]
    cols = {"demand": z(dem), "log freq": z(lf), "long-range": D["lr_nc"].astype(float), "copy": (D["kind"] == "copy").astype(float),
            "loss before": z(ya), "410m gain after 64k": z(load_loss("pythia-410m", 64000) - D["ref_final"])}
    X = np.column_stack([np.ones(keep.sum())] + [c[keep] for c in cols.values()])
    beta, *_ = np.linalg.lstsq(X, d[keep], rcond=None)
    r2 = 1 - ((d[keep] - X @ beta) ** 2).sum() / ((d[keep] - d[keep].mean()) ** 2).sum()
    print(f"{name} {a}->{b}: mean {d[keep].mean():+.3f}  R2 {r2:.3f}  " + "  ".join(f"{n} {v:+.3f}" for n, v in zip(cols, beta[1:])))
    # single-predictor correlations
    print("    corr: " + "  ".join(f"{n} {np.corrcoef(c[keep], d[keep])[0,1]:+.3f}" for n, c in cols.items()))

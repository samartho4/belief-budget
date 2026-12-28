# Exploratory (document half A only): which tokens does the training recipe decide?
# recipe share of a token group = 1 - (disagreement of same-start-and-order pairs) / (disagreement of other-start pairs)
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, itertools
from phase3 import setup
from analyse import load_loss
D, _ = setup()
ndoc = int(D["doc"].max()) + 1
rng = np.random.default_rng(12345)
docs = rng.permutation([d for d in range(ndoc) if d != 37])
half_a = set(docs[: len(docs) // 2].tolist())
part = sys.argv[1] if len(sys.argv) > 1 else "A"
inhalf = np.isin(D["doc"], list(half_a)) if part == "A" else (~np.isin(D["doc"], list(half_a)) & (D["doc"] != 37))
m = D["m"] & inhalf
CAP = 20.0
O, W1, W2, S1, DS1 = "pythia-160m", "pythia-160m-weight-seed1", "pythia-160m-weight-seed2", "pythia-160m-seed1", "pythia-160m-data-seed1"
same = [(O, W1), (O, W2), (W1, W2)]
unrel = [(O, S1), (W1, S1), (W2, S1)]
ref = np.minimum(load_loss("pythia-410m", 143000), CAP)
fr = np.log10(D["freq"] + 1)
groups = {}
for k in ["copy", "function", "word", "piece", "name", "number", "symbol"]:
    groups[f"kind={k}"] = D["kind"] == k
qs = np.quantile(ref[m], [0.2, 0.4, 0.6, 0.8])
for i in range(5):
    lo = -np.inf if i == 0 else qs[i - 1]; hi = np.inf if i == 4 else qs[i]
    groups[f"410m loss quintile {i}"] = (ref >= lo) & (ref < hi)
qf = np.quantile(fr[m], [0.2, 0.4, 0.6, 0.8])
for i in range(5):
    lo = -np.inf if i == 0 else qf[i - 1]; hi = np.inf if i == 4 else qf[i]
    groups[f"frequency quintile {i}"] = (fr >= lo) & (fr < hi)
pos = np.tile(np.arange(1023), len(D["u"]) // 1023)
groups["position < 64"] = pos < 64
groups["position >= 512"] = pos >= 512
for st in [64000, 100000]:
    y = {r: np.minimum(load_loss(r, st), CAP) for r in [O, W1, W2, S1]}
    def dis(pairs, g):
        v = []
        for a, b in pairs:
            x = y[a] - y[b]
            x = x - x[m].mean()
            v.append(np.mean(x[m & g] ** 2) / 2)
        return float(np.mean(v))
    allg = np.ones_like(m)
    print(f"\nstep {st}, documents half {part}: all tokens recipe share {1 - dis(same, allg) / dis(unrel, allg):.3f}  (n={int(m.sum())})")
    for name, g in groups.items():
        n = int((m & g).sum())
        if n < 300: continue
        du, ds = dis(unrel, g), dis(same, g)
        print(f"  {name:24s} n={n:6d}  unrelated {du:.3f}  same recipe {ds:.3f}  recipe share {1 - ds / du:+.3f}")

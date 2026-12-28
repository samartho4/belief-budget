from rl import *
import itertools
R6 = ["pythia-160m", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1", "pythia-160m-seed1", "pythia-160m-seed2"]
start = {r: ("orig" if i < 4 else r) for i, r in enumerate(R6)}
Y = {r: np.minimum(loss(r, FINAL), 20)[m] for r in R6}
def pairs(runs): return list(itertools.combinations(runs, 2))
def fit(runs, w=None, sep_ws=True):
    X, y = [], []
    for a, b in pairs(runs):
        same = start[a] == start[b]
        sd = same and ("weight-seed1" in a + b) and ("pythia-160m" in (a, b))  # orig-ws1: same start and same data order
        row = [1.0 if r in (a, b) else 0.0 for r in runs] + [1.0 if same and not (sep_ws and sd) else 0.0] + ([1.0 if sd else 0.0] if sep_ws else [])
        X.append(row); y.append(hv(Y[a] - Y[b], w))
    X, y = np.array(X), np.array(y)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    other = np.mean([v for v, row in zip(y, X) if row[len(runs)] == 0 and (not sep_ws or row[-1] == 0)])
    return b, other, X, y
for runs, lab in [(R6[:3] + R6[4:], "5 runs (ws1 out)"), (R6, "6 runs, orig-ws1 as its own category")]:
    b, other, X, y = fit(runs, sep_ws=(len(runs) == 6))
    k = len(runs)
    resid = y - X @ b; dof = len(y) - np.linalg.matrix_rank(X)
    se = np.sqrt(resid @ resid / dof * np.linalg.pinv(X.T @ X).diagonal())
    print(f"{lab}: same-start effect {b[k]:+.4f} (SE {se[k]:.4f}, {dof} dof) = {-b[k] / other:+.3f} of other-start mean {other:.3f}"
          + (f"; orig-ws1 (same start+data) effect {b[k+1]:+.4f} (SE {se[k+1]:.4f})" if len(b) > k + 1 else ""))
    reps = []
    for w in doc_boot(200, seed=4):
        bb, oo, *_ = fit(runs, w[m], sep_ws=(len(runs) == 6)); reps.append(-bb[k] / oo)
    print(f"   doc-bootstrap 95% interval of the relative same-start effect (runs fixed): [{np.percentile(reps, 2.5):+.3f}, {np.percentile(reps, 97.5):+.3f}]")
    if len(runs) == 5:
        for out in runs:
            rr = [r for r in runs if r != out]
            bb, oo, XX, yy = fit(rr, sep_ws=False)
            print(f"   leave out {out[12:] or 'orig':12s}: relative same-start effect {-bb[len(rr)] / oo:+.3f}")

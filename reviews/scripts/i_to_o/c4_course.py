from rl import *
import itertools
o, ds1, s1, ws1 = "pythia-160m", "pythia-160m-data-seed1", "pythia-160m-seed1", "pythia-160m-weight-seed1"
BAD = 97495
mk = m.copy(); mk[BAD] = False
def dis(a, b, s, mask=m, clip=None):
    ya, yb = loss(a, s), loss(b, s)
    if clip: ya, yb = np.minimum(ya, clip), np.minimum(yb, clip)
    return hv((ya - yb)[mask])
print("course ratio (orig-ds1)/(orig-s1) by step, frozen mask | clip20 | no-token:")
for s in [128, 512, 2000, 8000, 32000, 64000, FINAL]:
    print(f"  {s:>6}: {dis(o, ds1, s) / dis(o, s1, s):.3f} | {dis(o, ds1, s, clip=20) / dis(o, s1, s, clip=20):.3f} | {dis(o, ds1, s, mk) / dis(o, s1, s, mk):.3f}"
          f"   (disagreements {dis(o, ds1, s):.3f} / {dis(o, s1, s):.3f}; ds1-s1 {dis(ds1, s1, s):.3f})")
print("other single-pair ratios at the end (same-start pair / other-start pair), clipped at 20:")
SAME = [o, ds1, "pythia-160m-data-seed2"]; DIFF = [s1, "pythia-160m-seed2"]
ps = list(itertools.combinations(SAME, 2)); pdf = [(a, b) for a in SAME for b in DIFF] + [tuple(DIFF)]
vs = {p: dis(*p, FINAL, clip=20) for p in ps}; vd = {p: dis(*p, FINAL, clip=20) for p in pdf}
r = [vs[a] / vd[b] for a in ps for b in pdf]
print(f"  {len(r)} ratios: min {min(r):.3f} median {np.median(r):.3f} max {max(r):.3f}")
print("  same-start pairs:", {f'{a[12:]}|{b[12:]}': round(v, 3) for (a, b), v in vs.items()})
print("  other-start pairs:", {f'{a[12:]}|{b[12:]}': round(v, 3) for (a, b), v in vd.items()})
# run-effects model: d_ij = a_i + a_j + beta*[same start] (+ noise), OLS over the 10 pairs of the 5 runs (ws1 out)
runs = SAME + DIFF
X, y = [], []
for p, v in list(vs.items()) + list(vd.items()):
    row = np.zeros(len(runs) + 1); row[runs.index(p[0])] = 1; row[runs.index(p[1])] = 1; row[-1] = 1.0 if p in vs else 0.0
    X.append(row); y.append(v)
X, y = np.array(X), np.array(y)
b, res, rk, _ = np.linalg.lstsq(X, y, rcond=None)
fit = X @ b; resid = y - fit; dof = len(y) - rk
se = np.sqrt((resid @ resid / dof) * np.linalg.pinv(X.T @ X)[-1, -1])
print(f"run-effects model (5 runs, clipped): same-start effect {b[-1]:+.4f} +- {se:.4f} (SE, {dof} dof); relative to mean other-start {b[-1] / np.mean(list(vd.values())):+.3f}")
print("  run effects:", {r_[12:] or 'orig': round(float(v), 4) for r_, v in zip(runs, b[:-1])})
# leave-one-run-out lasting share
for out in runs:
    s_ = [v for p, v in vs.items() if out not in p]; d_ = [v for p, v in vd.items() if out not in p]
    print(f"  without {out[12:] or 'orig':12s}: lasting share {1 - np.mean(s_) / np.mean(d_):+.3f} ({len(s_)} same, {len(d_)} other)")
# weight-seed 1 (same init; same data order per arXiv 2610.30884) at 100k, before its slump
for s in [64000, 100000, FINAL]:
    if s in steps(ws1):
        print(f"step {s}: orig-ws1 {dis(o, ws1, s, clip=20):.3f}  orig-s1 {dis(o, s1, s, clip=20):.3f}  ratio {dis(o, ws1, s, clip=20) / dis(o, s1, s, clip=20):.3f}; ws1-s1 {dis(ws1, s1, s, clip=20):.3f}"
              + (f"; orig-ds1 {dis(o, ds1, s, clip=20):.3f}, ds1-ws1 {dis(ds1, ws1, s, clip=20):.3f}" if s in steps(ds1) else ""))

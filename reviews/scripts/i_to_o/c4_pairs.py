from rl import *
import itertools
SAME = ["pythia-160m", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1"]
DIFF = ["pythia-160m-seed1", "pythia-160m-seed2"]
PS = list(itertools.combinations(SAME, 2)); PD = [(a, b) for a in SAME for b in DIFF] + [tuple(DIFF)]
Y = {r: loss(r, FINAL) for r in SAME + DIFF}
bad = np.flatnonzero(m & (doc == 75) & (pos == 310))
print("outlier token idx", bad, {r.replace('pythia-160m', '160m'): round(float(Y[r][bad[0]]), 1) for r in Y})
def analysis(mask, clip=None, drop=(), label=""):
    d = {}
    for a, b in PS + PD:
        ya, yb = Y[a][mask], Y[b][mask]
        if clip is not None:
            ya, yb = np.minimum(ya, clip), np.minimum(yb, clip)
        d[(a, b)] = hv(ya - yb)
    ps = [p for p in PS if not set(p) & set(drop)]; pd = [p for p in PD if not set(p) & set(drop)]
    s, t = np.mean([d[p] for p in ps]), np.mean([d[p] for p in pd])
    print(f"{label:44s} same {s:.3f} ({len(ps)}) other {t:.3f} ({len(pd)})  lasting share {1 - s / t:+.3f}")
    return d
m_nobad = m.copy(); m_nobad[bad] = False
d0 = analysis(m, label="frozen mask, all 6 runs")
analysis(m, drop=["pythia-160m-weight-seed1"], label="frozen mask, ws1 out")
d1 = analysis(m_nobad, label="one token (doc75 pos310) removed, all runs")
analysis(m_nobad, drop=["pythia-160m-weight-seed1"], label="one token removed, ws1 out")
for c in [20, 30]:
    analysis(m, clip=c, label=f"losses clipped at {c}, all runs")
    analysis(m, clip=c, drop=["pythia-160m-weight-seed1"], label=f"losses clipped at {c}, ws1 out")
analysis(np.ones_like(m), label="all tokens (frozen robustness)")
analysis(np.ones_like(m), clip=20, label="all tokens, clipped at 20")
analysis(np.ones_like(m), clip=20, drop=["pythia-160m-weight-seed1"], label="all tokens, clipped at 20, ws1 out")
print("\npair disagreements: frozen mask -> one token removed")
for p in PS + PD:
    print(f"  {'S' if p in PS else 'D'} {p[0].replace('pythia-160m','160m'):18s} {p[1].replace('pythia-160m','160m'):18s} {d0[p]:.3f} -> {d1[p]:.3f}")
print("means on mask without the token:", {r.replace('pythia-160m','160m'): round(float(Y[r][m_nobad].mean()), 4) for r in Y})

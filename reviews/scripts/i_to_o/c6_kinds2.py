from rl import *
base = m & (doc != 37)
KINDS = ["name", "piece", "word", "number", "symbol", "function", "copy"]
other = {"pythia-14m": "pythia-31m", "pythia-31m": "pythia-14m", "pythia-70m": "pythia-31m", "pythia-160m": "pythia-70m", "pythia-410m": "pythia-160m"}
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    st = sorted(set(steps(n)) & set(steps(n + "-seed1")))
    Dd = {s: (loss(n, s) - loss(n + "-seed1", s)) for s in [16000, 64000, FINAL] if s in st}
    fin = Dd[FINAL]
    x = fin[base] - fin[base].mean(); sq = x ** 2 / 2; k = kinds[base]
    diff = ((loss(other[n], FINAL) + loss(other[n] + "-seed1", FINAL)) / 2)[base]   # small-model difficulty from another size
    dec = np.digitize(diff, np.quantile(diff, np.linspace(0, 1, 11)[1:-1]))
    def matched(kk, ref):
        w = np.bincount(dec[k == ref], minlength=10) / (k == ref).sum()
        mk = np.array([sq[(k == kk) & (dec == j)].mean() if ((k == kk) & (dec == j)).sum() >= 30 else np.nan for j in range(10)])
        ok = ~np.isnan(mk); return float((w[ok] * mk[ok]).sum() / w[ok].sum())
    raw = {kk: sq[k == kk].mean() for kk in KINDS}
    print(f"\n{n} (difficulty from {other[n]} runs)")
    print("   raw ratio to function:        ", " ".join(f"{kk} {raw[kk] / raw['function']:.1f}" for kk in KINDS))
    print("   matched ratio to function:    ", " ".join(f"{kk} {matched(kk, 'function') / raw['function']:.1f}" for kk in KINDS))
    print("   raw ratio to copy:            ", " ".join(f"{kk} {raw[kk] / raw['copy']:.1f}" for kk in KINDS))
    print("   matched ratio to copy:        ", " ".join(f"{kk} {matched(kk, 'copy') / raw['copy']:.1f}" for kk in KINDS))
    # turnover by kind with doc-bootstrap intervals
    reps = {kk: [] for kk in KINDS}
    pt = {}
    for kk in KINDS:
        g = base & (kinds == kk)
        pt[kk] = [corr(Dd[s][g], fin[g]) for s in [16000, 64000]]
    for w in doc_boot(200, seed=1):
        for kk in KINDS:
            g = base & (kinds == kk)
            reps[kk].append(corr(Dd[64000][g], fin[g], w[g]))
    print("   P(16k), P(64k) [95% doc-bootstrap for 64k]:", "  ".join(f"{kk} {pt[kk][0]:.2f}/{pt[kk][1]:.2f} [{np.percentile(reps[kk], 2.5):.2f},{np.percentile(reps[kk], 97.5):.2f}]" for kk in KINDS))

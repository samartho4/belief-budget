from rl import *
sizes = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
nd = int(doc.max()) + 1
for n in sizes:
    st = sorted(set(steps(n)) & set(steps(n + "-seed1")))
    Dc = {}
    for clip in [None, 20]:
        D = {}
        for s in st:
            ya, yb = loss(n, s), loss(n + "-seed1", s)
            if clip: ya, yb = np.minimum(ya, clip), np.minimum(yb, clip)
            D[s] = ((ya - ya.mean()) - (yb - yb.mean()))[m]
        Dc[clip] = D
    D = Dc[None]; dm = doc[m]
    row = []
    for s in [4000, 64000, 100000]:
        if s not in D: continue
        p = corr(D[s], D[FINAL]); pc = corr(Dc[20][s], Dc[20][FINAL])
        jk = [corr(D[s][dm != k], D[FINAL][dm != k]) for k in range(nd)]
        i = int(np.argmax(np.abs(np.array(jk) - p)))
        # share of the covariance and of Var(d_end) from the 3 largest-contributing documents
        cov_k = np.array([((D[s] - D[s].mean()) * (D[FINAL] - D[FINAL].mean()))[dm == k].sum() for k in range(nd)])
        row.append(f"{s//1000}k P={p:.3f} clip20={pc:.3f} jackknife-doc range [{min(jk):.3f},{max(jk):.3f}] (most influential doc {i}); top-3 docs carry {np.sort(cov_k)[::-1][:3].sum() / cov_k.sum():.2f} of the covariance")
    print(n); [print("   ", r) for r in row]
    print("    disagreement at end: frozen", round(hv(D[FINAL]), 3), "clip20", round(hv(Dc[20][FINAL]), 3))

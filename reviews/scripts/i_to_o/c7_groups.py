from rl import *
dist = np.full(S * L, -1)
for sq in range(S):
    last = {}
    for i in range(1, L1):
        k = (int(toks[sq, i - 1]), int(toks[sq, i]))
        if k in last: dist[sq * L + i - 1] = i - last[k]
        last[k] = i
keep = (doc != 37) & (pos >= 128)
groups = {"copy, source <64 back": keep & (dist > 0) & (dist < 64), "copy, 64-127 back": keep & (dist >= 64) & (dist < 128),
          "copy, >=128 back": keep & (dist >= 128), "not a copy": keep & (dist < 0)}
for n in ["pythia-31m", "pythia-70m", "pythia-160m"]:
    f0, f1, s0, s1 = loss(n, 64000), loss(n, FINAL), loss(n, 64000, True), loss(n, FINAL, True)
    dB = (s1 - f1) - (s0 - f0); dF = f1 - f0
    tot_B = dB[keep].sum(); tot_F = dF[keep].sum()
    print(f"{n}: d(full) {dF[keep].mean():+.4f}, d(benefit) {dB[keep].mean():+.4f}")
    for g, mk in groups.items():
        print(f"   {g:22s} n={mk.sum():6d} d(full) {dF[mk].mean():+.4f} d(benefit) {dB[mk].mean():+.4f}  share of total d(benefit) {dB[mk].sum() / tot_B:+.2f}, of d(full) {dF[mk].sum() / tot_F:+.2f}")

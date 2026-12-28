from rl import *
runs = ["pythia-160m", "pythia-160m-seed1", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1", "pythia-160m-seed2"]
Y = {r: loss(r, FINAL) for r in runs}
out = ~m
print("unmasked tokens", out.sum())
for r in runs:
    y = Y[r]
    print(f"{r:28s} mean all {y.mean():.4f} masked {y[m].mean():.4f} unmasked {y[out].mean():.3f}  max {y.max():.1f}  n(loss>15) {(y>15).sum()}")
for r in ["pythia-160m", "pythia-160m-seed1", "pythia-70m", "pythia-70m-seed1", "pythia-31m", "pythia-14m", "pythia-410m"]:
    for s in [64000, 100000, 143000]:
        if s in steps(r):
            y = loss(r, s)
            print(f"  {r:22s} {s:>6}: unmasked mean {y[out].mean():.3f}, masked {y[m].mean():.4f}, n(loss>15) {(y>15).sum()}, top tokens", np.unique(tgt[y > 15], return_counts=True)[0][:5] if (y>15).sum() else "")
y0 = Y["pythia-160m"]
big = y0 > 15
print("160m final, tokens with loss > 15:", big.sum(), "targets:", np.unique(tgt[big], return_counts=True), "prev:", np.unique(prev[big], return_counts=True)[0][:10])
print("positions", pos[big][:20], "docs", np.unique(doc[big], return_counts=True))

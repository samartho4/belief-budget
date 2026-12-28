from rl import *
st = [100000, 120000, 133000, 138000, 141000, 142000, 143000]
for n in ["pythia-14m", "pythia-31m"]:
    for lab, mk, clip in [("frozen mask", m, None), ("clip 20", m, 20), ("no doc37", m & (doc != 37), None)]:
        Ya = {s: loss(n, s) for s in st}; Yb = {s: loss(n + "-seed1", s) for s in st}
        if clip:
            Ya = {s: np.minimum(v, clip) for s, v in Ya.items()}; Yb = {s: np.minimum(v, clip) for s, v in Yb.items()}
        D = {s: (Ya[s] - Ya[s].mean() - (Yb[s] - Yb[s].mean()))[mk] for s in st}
        print(f"\n{n} [{lab}]")
        print("  corr matrix of run differences (rows/cols = 100k,120k,133k,138k,141k,142k,143k):")
        for a in st:
            print("   ", " ".join(f"{corr(D[a], D[b]):.3f}" for b in st))
        # within-run change between adjacent checkpoints, per run; and the change's share of the run difference variance
        for r, Y in [(n, Ya), (n + "-seed1", Yb)]:
            ch = [(a, b, np.var((Y[b] - Y[b].mean() - (Y[a] - Y[a].mean()))[mk])) for a, b in zip(st[:-1], st[1:])]
            print(f"  {r:18s} var of change (means removed):", " ".join(f"{a//1000}-{b//1000}k {v:.4f}" for a, b, v in ch),
                  f"| mean loss: " + " ".join(f"{Y[s][mk].mean():.3f}" for s in st))
        print("  var of the run difference at 143k:", round(float(np.var(D[143000])), 4))

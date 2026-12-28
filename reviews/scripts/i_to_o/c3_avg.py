from rl import *
late = [138000, 141000, 142000, 143000]
for n in ["pythia-14m", "pythia-31m"]:
    A = {s: loss(n, s) for s in late}; B = {s: loss(n + "-seed1", s) for s in late}
    a4, b4 = np.mean([A[s] for s in late], 0), np.mean([B[s] for s in late], 0)
    base = hv((A[FINAL] - B[FINAL])[m] - 0)
    f = lambda x, y: hv((x - x.mean() - (y - y.mean()))[m])
    d_end = f(A[FINAL], B[FINAL]); d_both = f(a4, b4); d_A = f(a4, B[FINAL]); d_B = f(A[FINAL], b4)
    print(f"{n}: end {d_end:.4f}; both averaged {d_both:.4f} ({1 - d_both / d_end:.3f} lower); only original averaged {1 - d_A / d_end:.3f} lower; only seed1 averaged {1 - d_B / d_end:.3f} lower")
    # expected reduction if each checkpoint carried an independent nugget of variance v_r for run r
    vA = np.mean([np.var((A[b] - A[b].mean() - (A[a] - A[a].mean()))[m]) for a, b in zip(late[:-1], late[1:])]) / 2
    vB = np.mean([np.var((B[b] - B[b].mean() - (B[a] - B[a].mean()))[m]) for a, b in zip(late[:-1], late[1:])]) / 2
    print(f"   nugget variance per checkpoint: original {vA:.4f}, seed1 {vB:.4f}; share of Var(diff) {vA / (2 * d_end):.3f} / {vB / (2 * d_end):.3f}; predicted reduction from averaging 4: {0.75 * (vA + vB) / (2 * d_end):.3f}")

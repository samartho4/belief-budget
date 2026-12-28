from rl import *
keep = (doc != 37) & (pos >= 128)
print("tokens kept", keep.sum())
for n in ["pythia-31m", "pythia-70m", "pythia-160m"]:
    print(f"\n{n}: mean loss (all tokens) by step:", {s: round(float(loss(n, s).mean()), 4) for s in steps(n) if s >= 32000},
          " seed1:", {s: round(float(loss(n + "-seed1", s).mean()), 4) for s in steps(n + "-seed1") if s >= 32000})
    f0, f1 = loss(n, 64000), loss(n, FINAL)
    s0, s1 = loss(n, 64000, window=True), loss(n, FINAL, window=True)
    for lab, kp in [("pos>=128, no doc37 (author)", keep), ("pos>=128, all docs", pos >= 128), ("pos>=128, no doc37, clip20", keep)]:
        F0, F1, S0_, S1_ = f0, f1, s0, s1
        if "clip" in lab:
            F0, F1, S0_, S1_ = [np.minimum(v, 20) for v in (f0, f1, s0, s1)]
        dF = (F1 - F0)[kp].mean(); dS = (S1_ - S0_)[kp].mean(); dB = ((S1_ - F1) - (S0_ - F0))[kp].mean()
        reps = []
        for w in doc_boot(300, seed=2):
            ww = w[kp]
            a = np.average((F1 - F0)[kp], weights=ww); b = np.average(((S1_ - F1) - (S0_ - F0))[kp], weights=ww)
            reps.append((a, b, -b / a if a != 0 else np.nan))
        reps = np.array(reps)
        print(f"  {lab:30s} d(full) {dF:+.4f} [{np.percentile(reps[:,0],2.5):+.4f},{np.percentile(reps[:,0],97.5):+.4f}]  d(short) {dS:+.4f}  d(benefit) {dB:+.4f} [{np.percentile(reps[:,1],2.5):+.4f},{np.percentile(reps[:,1],97.5):+.4f}]  share from lost distant use {-dB / dF:.2f} [{np.nanpercentile(reps[:,2],2.5):.2f},{np.nanpercentile(reps[:,2],97.5):.2f}]")
    # per-document view: how concentrated is the change?
    dfull_doc = np.bincount(doc[keep], weights=(f1 - f0)[keep], minlength=76) / keep.sum()
    dben_doc = np.bincount(doc[keep], weights=((s1 - f1) - (s0 - f0))[keep], minlength=76) / keep.sum()
    o = np.argsort(-np.abs(dfull_doc))[:4]
    print("   largest docs' contributions to d(full):", {int(i): round(float(dfull_doc[i]), 4) for i in o}, " to d(benefit):", {int(i): round(float(dben_doc[i]), 4) for i in np.argsort(-np.abs(dben_doc))[:4]})

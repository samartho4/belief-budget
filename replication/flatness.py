import json, numpy as np, sys
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
for name, r in R.items():
    tr = r["trajectory"]; steps = np.array([t["step"] for t in tr]); ex = np.array([t["kl_joint"] for t in tr])
    r1 = np.array([t["ret1"] for t in tr]); r2 = np.array([t["ret2"] for t in tr])
    N = steps[-1]; at = [int(np.argmin(abs(steps - f * N))) for f in (.25, .5, .75, .9, 1)]
    lc = np.array(r["loss_curve_mean100"])
    print(f"{name}: N={N}  excess loss (nats) at steps {steps[at].tolist()}")
    for s in range(ex.shape[1]):
        a, b = lc[s, -20:-10].mean(), lc[s, -10:].mean()
        print(f"   seed {s}: " + " ".join(f"{ex[i, s]:.4f}" for i in at) + f"   | drop 75%->100%: {ex[at[2], s]-ex[at[-1], s]:+.4f}"
              + f" | train loss, mean of steps N-2000..N-1000 vs last 1000: {a:.4f} {b:.4f}"
              + f" | ret@75% ({r1[at[2], s]:.3f},{r2[at[2], s]:.3f}) ret@end ({r1[-1, s]:.3f},{r2[-1, s]:.3f})")

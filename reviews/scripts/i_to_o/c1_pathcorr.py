from rl import *
T0 = np.stack([loss("pythia-410m", s) for s in steps("pythia-410m")])
def lf(traj, target):
    mm = traj.mean(1)
    for a in range(len(mm) - 1):
        if mm[a] > target >= mm[a + 1]:
            lam = (mm[a] - target) / (mm[a] - mm[a + 1]); return (1 - lam) * traj[a] + lam * traj[a + 1]
for n in ["pythia-70m", "pythia-160m"]:
    st = sorted(set(steps(n)) & set(steps(n + "-seed1")))
    D, Dp = {}, {}
    for s in st:
        ya, yb = loss(n, s), loss(n + "-seed1", s)
        la, lb = lf(T0, ya.mean()), lf(T0, yb.mean())
        if la is None or lb is None: continue
        D[s] = ((ya - ya.mean()) - (yb - yb.mean()))[m]; Dp[s] = ((ya - la) - (yb - lb))[m]
    print(n, "plain | path-corrected persistence:", " ".join(f"{s//1000}k {corr(D[s], D[FINAL]):.3f}|{corr(Dp[s], Dp[FINAL]):.3f}" for s in D if 2000 <= s < FINAL))
    print("   corr(plain end diff, path-corrected end diff):", round(corr(D[FINAL], Dp[FINAL]), 3), " var ratio", round(float(np.var(Dp[FINAL]) / np.var(D[FINAL])), 3))

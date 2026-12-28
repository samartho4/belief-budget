from rl import *
T0 = np.stack([loss("pythia-410m", s) for s in steps("pythia-410m")]); T1 = np.stack([loss("pythia-410m-seed1", s) for s in steps("pythia-410m-seed1")])
def lf(traj, target):
    mm = traj.mean(1)
    for a in range(len(mm) - 1):
        if mm[a] > target >= mm[a + 1]:
            lam = (mm[a] - target) / (mm[a] - mm[a + 1]); return (1 - lam) * traj[a] + lam * traj[a + 1]
def split(n, mask, clip=None):
    y0, y1, t0, t1 = loss(n, FINAL), loss(n + "-seed1", FINAL), T0, T1
    if clip: y0, y1, t0, t1 = [np.minimum(v, clip) for v in (y0, y1, T0, T1)]
    r0, r1 = (y0 - lf(t0, y0.mean()))[mask], (y1 - lf(t1, y1.mean()))[mask]
    e0 = (y0 - (t0[-1] + y0.mean() - t0[-1].mean()))[mask]; e1 = (y1 - (t1[-1] + y1.mean() - t1[-1].mean()))[mask]
    cov = np.mean((r0 - r0.mean()) * (r1 - r1.mean())); null = (np.mean(e0**2) + np.mean(e1**2)) / 2; q = (np.mean(r0**2) + np.mean(r1**2)) / 2
    return f"path {1 - q / null:.3f} / systematic {cov / null:.3f} / noise {(q - cov) / null:.3f}  (corr of runs' residuals {cov / np.sqrt(r0.var() * r1.var()):.2f})"
mk = m.copy(); mk[97495] = False
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]:
    print(f"{n:12s} frozen: {split(n, m)}\n{'':12s} clip20: {split(n, m, 20)}\n{'':12s} clip20, no doc37: {split(n, m & (doc != 37), 20)}")

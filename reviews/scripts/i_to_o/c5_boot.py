from rl import *
T0 = np.stack([loss("pythia-410m", s) for s in steps("pythia-410m")])
T1 = np.stack([loss("pythia-410m-seed1", s) for s in steps("pythia-410m-seed1")])
def lf(traj, target):
    mm = traj.mean(1)
    for a in range(len(mm) - 1):
        if mm[a] > target >= mm[a + 1]:
            lam = (mm[a] - target) / (mm[a] - mm[a + 1]); return (1 - lam) * traj[a] + lam * traj[a + 1]
def resid(n, s, clip):
    y0, y1 = loss(n, s), loss(n + "-seed1", s)
    t0, t1 = T0, T1
    if clip: y0, y1, t0, t1 = np.minimum(y0, clip), np.minimum(y1, clip), np.minimum(T0, clip), np.minimum(T1, clip)
    return y0 - lf(t0, y0.mean()), y1 - lf(t1, y1.mean())
def wcov(a, b, w):
    w = w / w.sum(); return float((w * (a - (w * a).sum()) * (b - (w * b).sum())).sum())
for n in ["pythia-70m", "pythia-160m"]:
    for lab, mask, clip in [("frozen", m, None), ("clip20, no doc37", m & (doc != 37), 20)]:
        R = {s: resid(n, s, clip) for s in [4000, 64000, 100000, FINAL]}
        est = {s: wcov(R[s][0][mask], R[s][1][mask], np.ones(mask.sum())) for s in R}
        reps = []
        for w in doc_boot(300, seed=3):
            ww = w[mask]
            e = {s: wcov(R[s][0][mask], R[s][1][mask], ww) for s in R}
            reps.append([e[FINAL] - e[4000], e[FINAL] - e[64000], e[FINAL] - e[100000]])
        reps = np.array(reps)
        print(f"{n} [{lab}] systematic var: " + " ".join(f"{s//1000}k {v:.3f}" for s, v in est.items()))
        for i, (lab2, s) in enumerate([("end-4k", 4000), ("end-64k", 64000), ("end-100k", 100000)]):
            print(f"    {lab2}: {est[FINAL] - est[s]:+.3f} [{np.percentile(reps[:, i], 2.5):+.3f}, {np.percentile(reps[:, i], 97.5):+.3f}]")
    # per-document share of the end-of-training systematic covariance (frozen)
    r0, r1 = resid(n, FINAL, None); a = r0[m] - r0[m].mean(); b = r1[m] - r1[m].mean()
    c = np.bincount(doc[m], weights=a * b, minlength=76); c = c / c.sum()
    q0, q1 = resid(n, 4000, None); a4 = q0[m] - q0[m].mean(); b4 = q1[m] - q1[m].mean()
    c4 = np.bincount(doc[m], weights=a4 * b4, minlength=76); c4 = c4 / c4.sum()
    print(f"    doc 37 share of systematic covariance: end {c[37]:.2f}, step 4k {c4[37]:.2f}; top-3 docs at end {np.round(np.sort(c)[::-1][:3], 2)} ({np.argsort(-c)[:3]})")

from rl import *
T0 = np.stack([loss("pythia-410m", s) for s in steps("pythia-410m")])
T1 = np.stack([loss("pythia-410m-seed1", s) for s in steps("pythia-410m-seed1")])
S0, S1 = steps("pythia-410m"), steps("pythia-410m-seed1")
def lf(traj, target):
    mm = traj.mean(1)
    for a in range(len(mm) - 1):
        if mm[a] > target >= mm[a + 1]:
            lam = (mm[a] - target) / (mm[a] - mm[a + 1])
            return (1 - lam) * traj[a] + lam * traj[a + 1], a, lam
    return None, None, None
BAD = 97495
def decompose(y0, y1, mask, clip=None):
    if clip is not None:
        y0, y1 = np.minimum(y0, clip), np.minimum(y1, clip)
        t0, t1 = np.minimum(T0, clip), np.minimum(T1, clip)
    else:
        t0, t1 = T0, T1
    p0, a0, l0 = lf(t0, y0.mean()); p1, a1, l1 = lf(t1, y1.mean())
    if p0 is None or p1 is None:
        return None
    r0, r1 = (y0 - p0)[mask], (y1 - p1)[mask]
    e0 = (y0 - (t0[-1] + y0.mean() - t0[-1].mean()))[mask]; e1 = (y1 - (t1[-1] + y1.mean() - t1[-1].mean()))[mask]
    cov = np.mean((r0 - r0.mean()) * (r1 - r1.mean()))
    null = (np.mean(e0 ** 2) + np.mean(e1 ** 2)) / 2
    return dict(sys_var=cov, sys_share=cov / null, corr=cov / np.sqrt(r0.var() * r1.var()), null=null,
                match=(S0[a0], S0[a0 + 1], round(l0, 2), S1[a1], S1[a1 + 1], round(l1, 2)),
                bad_contrib=((r0 - r0.mean()) * (r1 - r1.mean()))[np.flatnonzero(mask) == BAD].sum() / mask.sum() if mask[BAD] else 0.0)
m_nobad = m.copy(); m_nobad[BAD] = False
for n in ["pythia-31m", "pythia-70m", "pythia-160m"]:
    print(f"\n{n}")
    for s in [4000, 16000, 32000, 64000, 100000, 143000]:
        y0, y1 = loss(n, s), loss(n + "-seed1", s)
        row = []
        for lab, mk, cl in [("frozen", m, None), ("no tok", m_nobad, None), ("clip20", m, 20), ("no37", m & (doc != 37), None), ("no37+clip", m & (doc != 37), 20)]:
            r = decompose(y0, y1, mk, cl)
            row.append(f"{lab} {r['sys_var']:.3f}/{r['sys_share']:.3f}" if r else f"{lab} -")
        r = decompose(y0, y1, m)
        print(f"  {s:>6} match {r['match']}  token contrib {r['bad_contrib']:.4f} | " + "  ".join(row))
    y0, y1 = loss(n, 100000), loss(n + "-seed1", 100000)
    z0, z1 = loss(n, FINAL), loss(n + "-seed1", FINAL)
    print("  loss on token 97495 at 100k:", round(y0[BAD], 1), round(y1[BAD], 1), " at 143k:", round(z0[BAD], 1), round(z1[BAD], 1))

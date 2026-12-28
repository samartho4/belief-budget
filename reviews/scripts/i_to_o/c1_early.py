from rl import *
# 410m learning time: first checkpoint with at least half of the final gain
st410 = steps("pythia-410m")
traj = np.stack([loss("pythia-410m", s) for s in st410])
thr = u - 0.5 * g
reached = traj <= thr[None]
first = np.argmax(reached, 0); first[~reached.any(0)] = len(st410) - 1
t50 = np.array(st410)[first]
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    a, b = n, n + "-seed1"
    ya4, yb4, yaT, ybT = loss(a, 4000), loss(b, 4000), loss(a, FINAL), loss(b, FINAL)
    d4 = (ya4 - ya4.mean()) - (yb4 - yb4.mean()); dT = (yaT - yaT.mean()) - (ybT - ybT.mean())
    # WARNING: this selection uses the runs' own final losses and builds in a correlation (selection artifact); see c1_early2.py
    # tokens both runs had essentially learned by 4k: loss at 4k within 0.25 nats of own final loss, in both runs
    own_early = m & (ya4 - yaT < 0.25) & (yb4 - ybT < 0.25)
    rows = []
    for lab, mk in [("all masked", m), ("410m t50<=1000", m & (t50 <= 1000)), ("410m t50>=3000", m & (t50 >= 3000)),
                    ("learned by 4k in both runs", own_early)]:
        rows.append(f"{lab} (n={mk.sum()}): P(4k)={corr(d4[mk], dT[mk]):.3f}, disagr 4k {hv(d4[mk]):.3f} end {hv(dT[mk]):.3f}")
    print(n); [print("   ", r) for r in rows]

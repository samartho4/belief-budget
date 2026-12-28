from rl import *
sizes = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
alt = (u - loss("pythia-160m-seed2", FINAL) > 1) & (u - loss("pythia-160m-data-seed2", FINAL) > 1)  # mask independent of 410m and of every pair below
masks = {"m": m, "m_no37": m & (doc != 37), "all": np.ones_like(m), "alt160": alt}
print("alt mask size", alt.sum(), "overlap with m", (alt & m).sum())
res = {}
for n in sizes:
    a, b = n, n + "-seed1"
    st = sorted(set(steps(a)) & set(steps(b)))
    D = {}
    for s in st:
        ya, yb = loss(a, s), loss(b, s)
        D[s] = (ya - ya.mean()) - (yb - yb.mean())
    print(f"\n{n}  steps {st}")
    for mk, mm in masks.items():
        fin = D[FINAL][mm]
        p = {s: corr(D[s][mm], fin) for s in st if s != FINAL}
        dis = {s: hv(D[s][mm]) for s in st}
        print(f"  {mk:7s} P:", " ".join(f"{s//1000 if s>=1000 else s}{'k' if s>=1000 else ''}:{p[s]:.3f}" for s in st if s != FINAL and s >= 2000))
        print(f"  {mk:7s} disagreement:", " ".join(f"{s//1000 if s>=1000 else s}{'k' if s>=1000 else ''}:{dis[s]:.3f}" for s in st if s >= 1000))
        res[(n, mk)] = (p, dis)
import pickle; pickle.dump(res, open("c1_res.pkl", "wb"))

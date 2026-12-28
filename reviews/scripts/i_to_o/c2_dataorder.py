from rl import *
sizes = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
STEPS = [8000, 16000, 32000, 64000, 100000, FINAL]
D = {}
for n in sizes:
    for s in STEPS:
        if s in steps(n) and s in steps(n + "-seed1"):
            ya, yb = loss(n, s), loss(n + "-seed1", s)
            D[(n, s)] = ((ya - ya.mean()) - (yb - yb.mean()))[m & (doc != 37)]
print("Correlation of the orig-minus-seed1 difference between two sizes (doc 37 out): same step vs other steps")
for i, a in enumerate(sizes):
    for b in sizes[i + 1:]:
        same = [corr(D[(a, s)], D[(b, s)]) for s in STEPS if (a, s) in D and (b, s) in D]
        cross = [corr(D[(a, s)], D[(b, t)]) for s in STEPS for t in STEPS if s != t and (a, s) in D and (b, t) in D]
        print(f"  {a[7:]:>5} x {b[7:]:<5} same step: " + " ".join(f"{v:.3f}" for v in same) + f"   | mean over mismatched steps {np.mean(cross):.3f}")

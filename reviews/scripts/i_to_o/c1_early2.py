from rl import *
# Select tokens on step-4,000 values only (no use of the final losses), to avoid building in a correlation.
other_final = {"pythia-14m": "pythia-31m", "pythia-31m": "pythia-14m", "pythia-70m": "pythia-31m", "pythia-160m": "pythia-70m", "pythia-410m": "pythia-160m"}
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    a, b = n, n + "-seed1"
    ya4, yb4, yaT, ybT = loss(a, 4000), loss(b, 4000), loss(a, FINAL), loss(b, FINAL)
    d4 = (ya4 - ya4.mean()) - (yb4 - yb4.mean()); dT = (yaT - yaT.mean()) - (ybT - ybT.mean())
    oth = (loss(other_final[n], FINAL) + loss(other_final[n] + "-seed1", FINAL)) / 2
    rows = []
    for lab, mk in [("both runs' 4k loss < 1", m & (ya4 < 1) & (yb4 < 1)),
                    ("both runs' 4k loss < 0.3", m & (ya4 < 0.3) & (yb4 < 0.3)),
                    ("4k mean of runs <= another size's final + 0.1", m & ((ya4 + yb4) / 2 <= oth + 0.1))]:
        rows.append(f"{lab:46s} n={mk.sum():6d}: P(4k)={corr(d4[mk], dT[mk]):.3f}  disagr 4k {hv(d4[mk]):.3f} end {hv(dT[mk]):.3f}")
    print(n); [print("   ", r) for r in rows]

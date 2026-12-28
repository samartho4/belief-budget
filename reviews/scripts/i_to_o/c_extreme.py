from rl import *
runs = ["pythia-160m", "pythia-160m-seed1", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1", "pythia-160m-seed2",
        "pythia-70m", "pythia-70m-seed1", "pythia-31m", "pythia-31m-seed1", "pythia-14m", "pythia-14m-seed1", "pythia-410m", "pythia-410m-seed1"]
for r in runs:
    for s in steps(r):
        if s < 8000: continue
        y = loss(r, s)
        i = np.argsort(-y)[:3]
        if y[i[0]] > 30:
            print(f"{r:26s} {s:>6} top losses {np.round(y[i],1)} in-mask {m[i]} u {np.round(u[i],1)} 410m {np.round(ref_final[i],1)} doc {doc[i]} pos {pos[i]} tgt {tgt[i]} prev {prev[i]}")

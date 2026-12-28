from rl import *
late = [138000, 141000, 142000, 143000]
for n in ["pythia-14m", "pythia-31m"]:
    st = sorted(set(steps(n)) & set(steps(n + "-seed1")))
    D = {s: ((loss(n, s) - loss(n, s).mean()) - (loss(n + "-seed1", s) - loss(n + "-seed1", s).mean()))[m] for s in st}
    avg_end = np.mean([D[s] for s in late], 0)
    print(n, "persistence vs final checkpoint | vs average of last four checkpoints:")
    print("   ", " ".join(f"{s//1000}k {corr(D[s], D[FINAL]):.3f}|{corr(D[s], avg_end):.3f}" for s in st if 2000 <= s <= 120000))

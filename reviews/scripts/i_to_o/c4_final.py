from rl import *
import itertools
O, DS1, DS2, WS1, S1, S2 = ("pythia-160m", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1", "pythia-160m-seed1", "pythia-160m-seed2")
Y = {r: np.minimum(loss(r, FINAL), 20)[m] for r in (O, DS1, DS2, WS1, S1, S2)}
same5 = [(O, DS1), (O, DS2), (DS1, DS2)]
diff5 = [(a, b) for a in (O, DS1, DS2) for b in (S1, S2)] + [(S1, S2)]
same6 = same5 + [(DS1, WS1), (DS2, WS1)]          # ws1 = same start; data order = original's (arXiv 2610.30884), so orig-ws1 is left out
diff6 = diff5 + [(WS1, S1), (WS1, S2)]
def ls(ps, pdf, w=None):
    return 1 - np.mean([hv(Y[a] - Y[b], w) for a, b in ps]) / np.mean([hv(Y[a] - Y[b], w) for a, b in pdf])
for lab, ps, pdf in [("ws1 out (5 runs)", same5, diff5), ("ws1 in, orig-ws1 pair dropped", same6, diff6)]:
    est = ls(ps, pdf)
    reps = [ls(ps, pdf, w[m]) for w in doc_boot(300, seed=7)]
    print(f"{lab:32s} lasting share (losses clipped at 20) {est:+.3f} [{np.percentile(reps, 2.5):+.3f}, {np.percentile(reps, 97.5):+.3f}]")
print("orig-ws1 (same start, same data order):", round(hv(Y[O] - Y[WS1]), 3), " mean other-start:", round(float(np.mean([hv(Y[a] - Y[b]) for a, b in diff6])), 3))

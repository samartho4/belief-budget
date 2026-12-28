"""Turnover clock (PREREG.md, Addendum L): fits persistence = A exp(-k x), x = steps or learning-rate-weighted
steps still to come, on the values in outcomes_j.json, and prints predictions for values not yet seen."""
# Fit both clocks on the persistence values seen so far, predict the unseen ones (for Addendum L).
import json
from pathlib import Path

import numpy as np

d = json.load(open(Path(__file__).resolve().parents[1] / "results" / "pythia" / "outcomes_j.json"))["persistence"]
T, W = 143000, 1430
s = np.arange(T + 1)
lr = np.where(s < W, s / W, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - W) / (T - W))))
theta = np.concatenate([[0], np.cumsum(lr[:-1])])
def rem(t, kind): return float((T - t) if kind == "steps" else (theta[T] - theta[t]))
# The 29 values seen when Addendum L was written (later values are excluded so the frozen fit reproduces).
FROZEN = {"pythia-14m": range(2000, 100001), "pythia-31m": range(2000, 100001), "pythia-410m": range(2000, 64001),
          "pythia-70m": range(2000, 32001), "pythia-160m": range(4000, 4001)}
seen = [(n, int(st), e["est"]) for n, v in d.items() for st, e in v.items()
        if n in FROZEN and int(st) in FROZEN[n] and int(st) >= 2000]
assert len(seen) == 29, len(seen)
fits = {}
for kind in ["steps", "schedule"]:
    x = np.array([rem(t, kind) for _, t, _ in seen]); y = np.array([p for *_, p in seen])
    best = None
    for A in np.linspace(0.5, 3, 251):          # least squares on the persistence itself, A and k
        k = np.linspace(1e-6, 2e-4, 400)
        err = ((A * np.exp(-np.outer(k, x)) - y) ** 2).sum(1)
        i = err.argmin()
        if best is None or err[i] < best[0]: best = (err[i], A, k[i])
    fits[kind] = best[1:]
    print(kind, "A=%.3f k=%.3g rms=%.4f n=%d" % (best[1], best[2], np.sqrt(best[0] / len(x)), len(x)))
print("\npredictions (capped at 1):")
unseen = [("pythia-70m", 64000), ("pythia-70m", 100000)] + [("pythia-160m", t) for t in [8000, 16000, 32000, 64000, 100000]] + \
         [("same-start 160m pair", t) for t in [8000, 32000, 64000]]
for n, t in unseen:
    ps = {k: min(1.0, A * np.exp(-kk * rem(t, k))) for k, (A, kk) in fits.items()}
    print(f"  {n:22s} {t:>6}: schedule {ps['schedule']:.3f}   steps {ps['steps']:.3f}")

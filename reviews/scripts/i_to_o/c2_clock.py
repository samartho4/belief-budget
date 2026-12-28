import json, numpy as np
from scipy.optimize import least_squares
J = json.load(open("/home/claude/belief-budget/results/pythia/outcomes_j.json"))["persistence"]
K = json.load(open("/home/claude/belief-budget/results/pythia/outcomes_k.json"))["estimate"]["p_same"]
T, W = 143000, 1430
s = np.arange(T + 1)
lr = np.where(s < W, s / W, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - W) / (T - W))))
theta = np.concatenate([[0], np.cumsum(lr[:-1])])
PEAK = {"pythia-14m": 1e-3, "pythia-31m": 1e-3, "pythia-70m": 1e-3, "pythia-160m": 6e-4, "pythia-410m": 3e-4}
P = {n: {int(k): v["est"] for k, v in d.items()} for n, d in J.items()}
allpts = [(n, t, p) for n, d in P.items() for t, p in d.items() if 2000 <= t < T]
def seen_at_freeze(n, t):
    if n in ("pythia-14m", "pythia-31m"): return t <= 100000
    if n == "pythia-410m": return True
    if n == "pythia-70m": return t <= 32000
    if n == "pythia-160m": return t in (128, 4000)
    return False
frz = [x for x in allpts if seen_at_freeze(x[0], x[1])]
print("points at freeze", len(frz), " all", len(allpts))
clocks = {
    "lr_norm": lambda n, t: theta[T] - theta[t],
    "steps": lambda n, t: float(T - t),
    "lr_abs": lambda n, t: (theta[T] - theta[t]) * PEAK[n] / 1e-3,
}
def fit_exp(pts, clock, A_free=True):
    x = np.array([clock(n, t) for n, t, _ in pts]); y = np.array([p for *_, p in pts])
    def res(q): return (q[0] if A_free else 1.0) * np.exp(-q[1] * 1e-5 * x) - y
    r = least_squares(res, [0.9, 3.0]); return r.x, np.sqrt(np.mean(r.fun ** 2))
for lab, pts in [("freeze (29)", frz), ("all (47)", allpts), ("all, steps<=100k (", [x for x in allpts if x[1] <= 100000])]:
    for c in clocks:
        q, rms = fit_exp(pts, clocks[c])
        print(f"{lab:22s} {c:8s} A={q[0]:.3f} k={q[1]*1e-5:.3g} rms={rms:.4f} n={len(pts)}")
# other shapes in plain steps: power law p = A (t/T)^b ; logistic in log t
def fit_gen(pts, f, q0):
    t = np.array([tt for _, tt, _ in pts], float); y = np.array([p for *_, p in pts])
    r = least_squares(lambda q: f(q, t) - y, q0); return r.x, np.sqrt(np.mean(r.fun ** 2))
shapes = {"power (A (t/T)^b)": (lambda q, t: q[0] * (t / T) ** q[1], [0.9, 1.0]),
          "logistic in log t": (lambda q, t: q[0] / (1 + np.exp(-q[1] * (np.log(t) - q[2]))), [0.9, 2.0, 11.0])}
for lab, pts in [("freeze (29)", frz), ("all (47)", allpts)]:
    for nm, (f, q0) in shapes.items():
        q, rms = fit_gen(pts, f, q0)
        print(f"{lab:22s} steps, {nm:20s} params={np.round(q, 3)} rms={rms:.4f}")
# frozen curve and predictions vs a clock-free null: mean of other sizes' frozen-time values at the same step
A_L, K_L = 0.870, 3.29e-5
curve = lambda t: A_L * np.exp(-K_L * (theta[T] - theta[t]))
new = [("pythia-160m", t) for t in [8000, 16000, 32000, 64000, 100000]] + [("pythia-70m", t) for t in [64000, 100000]]
print("\n new value: observed | frozen curve (err) | null = mean of sizes seen at freeze at that step (err)")
ec, en = [], []
for n, t in new:
    others = [P[o][t] for o in P if o != n and t in P[o] and seen_at_freeze(o, t)]
    nul = np.mean(others); obs = P[n][t]
    ec.append(obs - curve(t)); en.append(obs - nul)
    print(f"  {n:12s} {t:>6}: {obs:.3f} | {curve(t):.3f} ({obs - curve(t):+.3f}) | {nul:.3f} ({obs - nul:+.3f}) from {len(others)} sizes")
ec, en = np.array(ec), np.array(en)
print(f"  rms error: curve {np.sqrt(np.mean(ec**2)):.3f} (within 0.10: {np.sum(abs(ec)<=0.1)}/7), null {np.sqrt(np.mean(en**2)):.3f} (within 0.10: {np.sum(abs(en)<=0.1)}/7)")
ps = {int(k): v for k, v in K.items()}
for t in [8000, 32000, 64000]:
    others = [P[o][t] for o in P if t in P[o] and seen_at_freeze(o, t)]
    print(f"  L2 same-start {t}: obs {ps[t]:.3f} curve {curve(t):.3f} ({ps[t]-curve(t):+.3f}) null {np.mean(others):.3f} ({ps[t]-np.mean(others):+.3f})")
# residuals of the 47-point LR fit by group
q, rms = fit_exp(allpts, clocks["lr_norm"])
print("\nresiduals of LR-normalised fit on all 47, by size (steps>=64k):")
for n in P:
    r = [(t, P[n][t] - q[0] * np.exp(-q[1] * 1e-5 * (theta[T] - theta[t]))) for t in sorted(P[n]) if 64000 <= t < T]
    print("  ", n, " ".join(f"{t//1000}k:{e:+.3f}" for t, e in r))
print("\nspread across sizes at equal step (max-min):", {t: round(max(P[n][t] for n in P if t in P[n]) - min(P[n][t] for n in P if t in P[n]), 3) for t in [4000, 8000, 16000, 32000, 64000, 100000]})
print("LR-weighted fraction used at steps:", {t: round(theta[t] / theta[T], 3) for t in [2000, 8000, 32000, 64000, 100000, 120000, 133000, 142000]})

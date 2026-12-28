import json, numpy as np
from scipy.optimize import least_squares
J = json.load(open("/home/claude/belief-budget/results/pythia/outcomes_j.json"))["persistence"]
T, W = 143000, 1430
s = np.arange(T + 1)
lr = np.where(s < W, s / W, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - W) / (T - W))))
theta = np.concatenate([[0], np.cumsum(lr[:-1])])
P = {n: {int(k): v["est"] for k, v in d.items()} for n, d in J.items()}
pts = [(n, t, p) for n, d in P.items() for t, p in d.items() if 2000 <= t < T]
def seen(n, t):
    return (n in ("pythia-14m", "pythia-31m") and t <= 100000) or n == "pythia-410m" or (n == "pythia-70m" and t <= 32000) or (n == "pythia-160m" and t in (128, 4000))
frz = [x for x in pts if seen(x[0], x[1])]
# power law in plain steps fitted at freeze time, out-of-sample on the 7 L1 values, the 4 M2 values and M1
t_ = np.array([t for _, t, _ in frz], float); y_ = np.array([p for *_, p in frz])
q = least_squares(lambda q: q[0] * (t_ / T) ** q[1] - y_, [0.9, 1]).x
pw = lambda t: q[0] * (t / T) ** q[1]
lrc = lambda t: 0.870 * np.exp(-3.29e-5 * (theta[T] - theta[t]))
new = [("pythia-160m", t) for t in [8000, 16000, 32000, 64000, 100000]] + [("pythia-70m", t) for t in [64000, 100000]] + \
      [(n, t) for n in ("pythia-14m", "pythia-31m") for t in (120000, 133000, 138000, 141000, 142000)]
e_lr, e_pw = [], []
for n, t in new:
    e_lr.append(P[n][t] - lrc(t)); e_pw.append(P[n][t] - pw(t))
e_lr, e_pw = np.array(e_lr), np.array(e_pw)
print(f"power law (freeze fit) A={q[0]:.3f} b={q[1]:.3f}")
print(f"out-of-sample on 7 L1 values: LR-curve rms {np.sqrt(np.mean(e_lr[:7]**2)):.3f} ({np.sum(abs(e_lr[:7])<=.1)}/7 within 0.1); power law rms {np.sqrt(np.mean(e_pw[:7]**2)):.3f} ({np.sum(abs(e_pw[:7])<=.1)}/7)")
print(f"out-of-sample on 10 late 14m/31m values (120k-142k): LR-curve rms {np.sqrt(np.mean(e_lr[7:]**2)):.3f}; power law rms {np.sqrt(np.mean(e_pw[7:]**2)):.3f}")
print("  late values  :", [round(P[n][t], 3) for n, t in new[7:]])
print("  LR curve     :", [round(float(lrc(t)), 3) for n, t in new[7:]])
print("  power law    :", [round(float(pw(t)), 3) for n, t in new[7:]])
# one common curve vs a curve per size (LR clock), all 47 values
x = np.array([theta[T] - theta[t] for _, t, _ in pts]); y = np.array([p for *_, p in pts]); g = np.array([n for n, _, _ in pts])
r1 = least_squares(lambda q: q[0] * np.exp(-q[1] * 1e-5 * x) - y, [0.9, 3]).fun
res = []
for n in P:
    i = g == n
    res.append(least_squares(lambda q: q[0] * np.exp(-q[1] * 1e-5 * x[i]) - y[i], [0.9, 3]).fun)
r2 = np.concatenate(res)
print(f"LR clock, one curve rms {np.sqrt(np.mean(r1**2)):.4f} (2 params) vs one curve per size rms {np.sqrt(np.mean(r2**2)):.4f} (10 params)")
for n in P:
    i = g == n
    qq = least_squares(lambda q: q[0] * np.exp(-q[1] * 1e-5 * x[i]) - y[i], [0.9, 3]).x
    print(f"   {n:12s} A={qq[0]:.3f} k={qq[1]*1e-5:.3g} n={i.sum()}")

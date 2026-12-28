# Exploratory: does run-difference persistence follow training steps or the learning-rate schedule?
import json, numpy as np
d = json.load(open("/home/claude/belief-budget/results/pythia/outcomes_j.json"))["persistence"]
T, W = 143000, 1430
s = np.arange(T + 1)
lr = np.where(s < W, s / W, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - W) / (T - W))))
theta = np.concatenate([[0], np.cumsum(lr[:-1])])
def remaining(t, kind): return (T - t) if kind == "steps" else (theta[T] - theta[t])
for kind in ["steps", "schedule"]:
    xs, ys, labs = [], [], []
    for n, v in d.items():
        for st, e in v.items():
            st = int(st)
            if st >= 2000 and e["est"] > 0.02:
                xs.append(remaining(st, kind)); ys.append(np.log(e["est"])); labs.append((n, st))
    xs, ys = np.array(xs, float), np.array(ys)
    # one-parameter: P = exp(-k x); two-parameter: P = A exp(-k x)
    k1 = -(xs @ ys) / (xs @ xs)
    r1 = ys + k1 * xs
    X = np.column_stack([np.ones_like(xs), -xs]); b, *_ = np.linalg.lstsq(X, ys, rcond=None)
    r2 = ys - X @ b
    print(f"{kind:9s} 1-par k={k1:.3g} rms(log)={np.sqrt((r1**2).mean()):.3f} | 2-par A={np.exp(b[0]):.2f} k={b[1]:.3g} rms={np.sqrt((r2**2).mean()):.3f}  n={len(xs)}")
    if kind == "schedule":
        half = np.log(2) / b[1]
        # where on the step axis does the half-life of the 2-par fit end, counted back from the end?
        idx = np.searchsorted(theta[T] - theta[::-1], half)
        print(f"   half-life {half:.0f} lr-steps = the last {idx} steps of training; total lr-steps {theta[T]:.0f}")
    else:
        print(f"   half-life {np.log(2) / b[1]:.0f} steps")

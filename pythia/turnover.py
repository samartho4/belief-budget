"""Turnover of run-to-run differences (PREREG.md, Addenda J, K, L, M): checks and the combined figure.

    python pythia/turnover.py

Reads results/pythia/outcomes_j.json (persistence for each size, written by phase5.py) and outcomes_k.json
(phase6.py), recomputes persistence for the same-start 160m pair, evaluates the frozen predictions of Addenda L
and M, and draws figures/pythia_turnover.png.

Outputs: results/pythia/outcomes_lm.json, figures/pythia_turnover.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, FINAL, RES  # noqa: E402

T, WARM = 143000, 1430
A_L, K_L = 0.870, 3.29e-5  # frozen in Addendum L
L1 = {"pythia-160m": [8000, 16000, 32000, 64000, 100000], "pythia-70m": [64000, 100000]}
L2 = [8000, 32000, 64000]
M_STEPS = {"near": 142000, "mid": [120000, 133000]}
SIZES = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
COLORS = ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def lr_weighted():
    s = np.arange(T + 1)
    lr = np.where(s < WARM, s / WARM, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - WARM) / (T - WARM))))
    return np.concatenate([[0], np.cumsum(lr[:-1])])


THETA = lr_weighted()


def to_come(step):
    return float(THETA[T] - THETA[step])


def curve(step):
    return A_L * np.exp(-K_L * to_come(step))


def evaluate(J, K):
    P = {n: {int(s): v["est"] for s, v in d.items()} for n, d in J["persistence"].items()}
    out = {"L1": {}, "L2": {}, "M1": {}, "M2": {}}
    for n, steps in L1.items():
        for s in steps:
            if s in P.get(n, {}):
                out["L1"][f"{n}@{s}"] = {"observed": P[n][s], "predicted": float(curve(s)),
                                         "pass": bool(abs(P[n][s] - curve(s)) <= 0.10)}
    if K is not None:
        for s in L2:
            v = K["estimate"]["p_same"].get(str(s))
            if v is not None:
                out["L2"][f"same-start@{s}"] = {"observed": v, "predicted": float(curve(s)), "pass": bool(abs(v - curve(s)) <= 0.10)}
    for n in ["pythia-14m", "pythia-31m"]:
        v = P.get(n, {}).get(M_STEPS["near"])
        if v is not None:
            out["M1"][n] = {"observed": v, "pass": bool(v < 0.95)}
        for s in M_STEPS["mid"]:
            if s in P.get(n, {}):
                out["M2"][f"{n}@{s}"] = {"observed": P[n][s], "predicted": float(curve(s)),
                                         "pass": bool(abs(P[n][s] - curve(s)) <= 0.10)}
    out["checks"] = {k: (all(v["pass"] for v in out[k].values()) if out[k] else None) for k in ["L1", "L2", "M1", "M2"]}
    # fits of both clocks on every value, for the record (not a prediction)
    pts = [(s, p) for n, d in P.items() for s, p in d.items() if 2000 <= s < FINAL]
    out["refit"] = {}
    for kind, x in [("lr_weighted", lambda s: to_come(s)), ("steps", lambda s: T - s)]:
        xs = np.array([x(s) for s, _ in pts], float)
        ys = np.array([p for _, p in pts])
        best = None
        for a in np.linspace(0.5, 2.5, 201):
            k = np.linspace(1e-6, 2e-4, 400)
            err = ((a * np.exp(-np.outer(k, xs)) - ys) ** 2).mean(1)
            i = int(err.argmin())
            if best is None or err[i] < best[0]:
                best = (float(err[i]), float(a), float(k[i]))
        out["refit"][kind] = {"rms": best[0] ** 0.5, "A": best[1], "k": best[2], "n": len(pts)}
    return P, out


def figure(P, K):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if "Inter" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    ncol = 2 if K is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(10.2 if ncol == 2 else 6.2, 4.0),
                             gridspec_kw={"width_ratios": [1.45, 1]} if ncol == 2 else None)
    a1 = axes[0] if ncol == 2 else axes
    used = lambda s: THETA[s] / THETA[T]  # noqa: E731
    u = np.linspace(0, 1, 300)
    a1.plot(u, A_L * np.exp(-K_L * THETA[T] * (1 - u)), color="#9a9a9a", linewidth=1.5, linestyle=(0, (4, 3)),
            zorder=1, label="curve frozen in Addendum L")
    for n, c in zip(SIZES, COLORS):
        d = P.get(n, {})
        st = sorted(s for s in d if 2000 <= s < FINAL)
        if not st:
            continue
        a1.plot([used(s) for s in st], [d[s] for s in st], color=c, linewidth=1.6, marker="o", markersize=4,
                label=n.replace("pythia-", ""), zorder=3)
    if K is not None:
        ps = {int(s): v for s, v in K["estimate"]["p_same"].items() if int(s) >= 2000}
        st = sorted(ps)
        a1.plot([used(s) for s in st], [ps[s] for s in st], color="#f47230", linewidth=1.6, marker="s",
                markersize=4.5, label="160m, same start", zorder=4)
    a1.set_xlim(0, 1.02)
    a1.set_ylim(-0.03, 1.03)
    a1.set_xlabel("share of the learning-rate budget used")
    a1.set_ylabel("correlation with the difference at the end")
    a1.set_title("Two runs' differences turn over on one clock", loc="left", fontsize=10)
    top = a1.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
    ticks = [8000, 32000, 64000, 100000, 143000]
    top.set_xticks([used(s) for s in ticks], [f"{s // 1000}k" for s in ticks])
    top.set_xlabel("training step", fontsize=9)
    top.tick_params(labelsize=8)
    a1.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    a1.scatter([1.0], [1.0], s=26, color="#3a3a3a", zorder=5)
    a1.annotate("the end", (1.0, 1.0), xytext=(-8, -2), textcoords="offset points", ha="right", va="center",
                fontsize=8, color="#3a3a3a")
    if K is not None:
        a2 = axes[1]
        e, c = K["estimate"], K["ci"]
        st = sorted(int(s) for s in e["ratio"])
        r = [e["ratio"][str(s)] for s in st]
        lo = [c["ratio"][str(s)][0] for s in st]
        hi = [c["ratio"][str(s)][1] for s in st]
        a2.fill_between(st, lo, hi, color="#f7d9ca", linewidth=0, zorder=1)
        a2.plot(st, r, color="#f47230", linewidth=1.8, marker="s", markersize=4.5, zorder=3,
                label="original vs data-seed 1,\nover original vs seed 1")
        w = K["robustness"].get("without_weight_seed1")
        if w:
            v = 1 - w["lasting_share"]
            a2.errorbar([FINAL], [v], yerr=[[v - (1 - w["ci"][1])], [(1 - w["ci"][0]) - v]], fmt="o", color="#3a3a3a",
                        markersize=5, capsize=3, zorder=4, label="all 160m pairs at the end\n(weight-seed 1 left out)")
        a2.axhline(1, color="#9a9a9a", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        a2.set_xscale("log")
        a2.set_ylim(0, 1.15)
        a2.set_xlabel("training step")
        a2.set_ylabel("same-start / other-start disagreement")
        a2.set_title("A shared start is forgotten early", loc="left", fontsize=10)
        a2.legend(frameon=False, fontsize=8, loc="lower right")
        a2.minorticks_off()
        a2.set_xticks([100, 1000, 10000, 100000], ["100", "1k", "10k", "100k"])
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "pythia_turnover.png", dpi=200)
    print("wrote pythia_turnover")


def main():
    J = json.loads((RES / "outcomes_j.json").read_text())
    kp = RES / "outcomes_k.json"
    K = json.loads(kp.read_text()) if kp.exists() else None
    P, out = evaluate(J, K)
    (RES / "outcomes_lm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["checks"]), json.dumps(out["refit"]))
    for k in ["L1", "L2", "M1", "M2"]:
        for name, v in out[k].items():
            print(f"  {k} {name}: observed {v['observed']:.3f}" + (f" predicted {v['predicted']:.3f}" if "predicted" in v
                                                                   else "") + f" {'pass' if v['pass'] else 'FAIL'}")
    figure(P, K)


if __name__ == "__main__":
    main()

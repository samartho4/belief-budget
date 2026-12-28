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
    PEAK = {"pythia-14m": 1e-3, "pythia-31m": 1e-3, "pythia-70m": 1e-3, "pythia-160m": 6e-4, "pythia-410m": 3e-4}
    pts_n = [(n, s, p) for n, d in P.items() for s, p in d.items() if 2000 <= s < FINAL]
    # power law in plain steps, p = A (t / T)^b (added after the review of 29 Dec)
    ys = np.array([p for *_, p in pts_n])
    lt = np.log(np.array([s for _, s, _ in pts_n], float) / T)
    best = None
    for b in np.linspace(0.05, 2.0, 400):
        a = float((ys * np.exp(b * lt)).sum() / np.exp(2 * b * lt).sum())
        err = float(((a * np.exp(b * lt) - ys) ** 2).mean())
        if best is None or err < best[0]:
            best = (err, a, float(b))
    out["refit"]["power_law_steps"] = {"rms": best[0] ** 0.5, "A": best[1], "b": best[2], "n": len(pts_n)}
    # learning rate actually applied (peak of each size times the schedule), exponential
    xs = np.array([PEAK[n] * to_come(s) for n, s, _ in pts_n], float)
    best = None
    for a in np.linspace(0.5, 2.5, 201):
        k = np.linspace(1e-3, 0.3, 600)
        err = ((a * np.exp(-np.outer(k, xs)) - ys) ** 2).mean(1)
        i = int(err.argmin())
        if best is None or err[i] < best[0]:
            best = (float(err[i]), float(a), float(k[i]))
    out["refit"]["actual_learning_rate"] = {"rms": best[0] ** 0.5, "A": best[1], "k": best[2], "n": len(pts_n)}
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
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
    for n, c in zip(SIZES, COLORS):
        d = P.get(n, {})
        st = sorted(s for s in d if 2000 <= s < FINAL)
        if st:
            a1.plot(st, [d[s] for s in st], color=c, linewidth=1.6, marker="o", markersize=3.5,
                    label=n.replace("pythia-", ""), zorder=3)
    a1.scatter([FINAL], [1.0], s=24, color="#3a3a3a", zorder=5)
    a1.annotate("the end", (FINAL, 1.0), xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                fontsize=8, color="#3a3a3a")
    a1.set_xscale("log")
    a1.set_xticks([2000, 8000, 32000, 143000], ["2k", "8k", "32k", "143k"])
    a1.minorticks_off()
    a1.set_ylim(-0.03, 1.05)
    a1.set_xlabel("training step")
    a1.set_ylabel("correlation with the difference at the end")
    a1.set_title("Two runs' differences are rewritten through training", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="upper left", title="size (original vs seed 1)", title_fontsize=8)
    # right: what sharing the start, or the start and the data order, buys
    lv_path = RES / "outcomes_n_levels.json"
    n_path = RES / "outcomes_n.json"
    if n_path.exists():
        N = json.loads(n_path.read_text())
        dr = N.get("drift", {})
        st = sorted(int(s) for s in dr)
        a2.plot(st, [dr[str(s)]["other_order"] for s in st], color="#f47230", linewidth=1.8, marker="s", markersize=4,
                label="same start, other data order", zorder=3)
        a2.plot(st, [dr[str(s)]["same_order"] for s in st], color="#1b64be", linewidth=1.8, marker="o", markersize=4,
                label="same start and data order", zorder=3)
    t_path = RES / "outcomes_t.json"
    if t_path.exists():
        T2 = json.loads(t_path.read_text())["course2"]
        st = sorted(int(s) for s in T2)
        a2.plot(st, [T2[str(s)]["other_order"] for s in st], color="#f47230", linewidth=1.4, linestyle=(0, (4, 2)),
                marker="s", markersize=3, zorder=3, label="second pair of each kind")
        a2.plot(st, [T2[str(s)]["same_order"] for s in st], color="#1b64be", linewidth=1.4, linestyle=(0, (4, 2)),
                marker="o", markersize=3, zorder=3)
    if lv_path.exists():
        L = json.loads(lv_path.read_text())
        for s, v in L.items():
            for k, col, mk in [("same start, other order", "#f47230", "s"), ("same start and order", "#1b64be", "o")]:
                if k in v["ratio"]:
                    r, (lo, hi) = v["ratio"][k], v["leave_one_run_out"][k]
                    a2.errorbar([int(s) * (1.04 if mk == "o" else 0.96)], [r], yerr=[[r - min(lo, r)], [max(hi, r) - r]],
                                fmt=mk, color=col, markersize=5, mfc="white", mew=1.5, capsize=2.5, zorder=4)
    a2.axhline(1, color="#9a9a9a", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    a2.set_xscale("log")
    a2.set_xticks([100, 1000, 10000, 100000], ["100", "1k", "10k", "100k"])
    a2.minorticks_off()
    a2.set_ylim(0, 1.12)
    a2.set_xlabel("training step")
    a2.set_ylabel("disagreement, as a share of unrelated runs'")
    a2.set_title("160m runs that share a start, or start and data", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="lower right")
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

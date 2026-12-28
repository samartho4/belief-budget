"""The universal path and where small models leave it (PREREG.md, Addendum I).

    python pythia/phase4.py [--boot 500]

For a small model of size S, training run s (0 = original, 1 = PolyPythias seed 1) and Pythia-410m path p
(0 = original run, 1 = seed 1), the residual is r[S,s,p] = loss of the small model minus learned first taken
from path p at the small model's mean loss. Run 0 is compared with path 0 and run 1 with path 1, so the two
residuals share no training run: their covariance estimates the systematic, size-specific departure from the
path; the rest of each residual is noise of one run or the other.

Outputs: results/pythia/outcomes_i.json, figures/pythia_departure.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
import rules as R  # noqa: E402
import tokens as TK  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import FIG, FINAL, OWN_GRID, RES, TEST_MODELS, WIDTH, loss_path, scored_steps  # noqa: E402

SEED1 = {n: n + "-seed1" for n in TEST_MODELS}
SIZES = ["pythia-31m", "pythia-70m", "pythia-160m"]


def setup():
    D, idx50 = P3.setup()
    G = np.load(RES / "grids.npz")
    k = list(G["k"])
    D["demand"] = {n: G["code"][k.index(WIDTH[n])].astype(np.float64) - D["ref_final"] for n in TEST_MODELS}
    return D, idx50


def residual(D, y, path):
    traj = D["traj"] if path == 0 else D["traj2"]
    lf = R.learned_first(traj, y.mean(), np.ones_like(y))[0]
    return None if lf is None else y - lf


def null_error(D, y, path):
    ref = D["ref_final"] if path == 0 else D["ref2_final"]
    b = ref + (y.mean() - ref.mean())
    return y - b


def wstats(a, b, w):
    wa = w / w.sum()
    ma, mb = (wa * a).sum(), (wa * b).sum()
    cov = (wa * (a - ma) * (b - mb)).sum()
    va, vb = (wa * (a - ma) ** 2).sum(), (wa * (b - mb) ** 2).sum()
    return cov, va, vb


def decompose(D, y0, y1, w):
    """Systematic departure (shared by independent runs) against noise, as shares of the null's error."""
    m = D["m"]
    r0, r1 = residual(D, y0, 0), residual(D, y1, 1)
    e0, e1 = null_error(D, y0, 0), null_error(D, y1, 1)
    ww = w[m]
    cov, v0, v1 = wstats(r0[m], r1[m], ww)
    n0 = (ww * e0[m] ** 2).sum() / ww.sum()
    n1 = (ww * e1[m] ** 2).sum() / ww.sum()
    q0 = (ww * r0[m] ** 2).sum() / ww.sum()
    q1 = (ww * r1[m] ** 2).sum() / ww.sum()
    null = (n0 + n1) / 2
    return {"systematic_share": cov / null, "noise_share": ((q0 + q1) / 2 - cov) / null,
            "path_share": 1 - (q0 + q1) / 2 / null, "corr_runs": cov / np.sqrt(v0 * v1),
            "systematic_var": cov}


def cross_corr(D, ya0, yb1, w):
    """Correlation of the departures of two sizes, from runs and paths that share nothing."""
    m = D["m"]
    ra, rb = residual(D, ya0, 0), residual(D, yb1, 1)
    cov, va, vb = wstats(ra[m], rb[m], w[m])
    return cov / np.sqrt(va * vb)


def boot_dict(fn, D, n, rng):
    est = fn(np.ones(len(D["m"])))
    ndoc = int(D["doc"].max()) + 1
    reps = {k: [] for k in est}
    for _ in range(n):
        cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
        e = fn(cnt[D["doc"]])
        for k in reps:
            reps[k].append(e[k])
    return {k: {"est": float(v), "lo": float(np.percentile(reps[k], 2.5)), "hi": float(np.percentile(reps[k], 97.5))}
            for k, v in est.items()}


def demand_fit(D, a, name, w):
    """Seed-averaged departure regressed on dimension demand at the model's width, with fixed effects."""
    m = D["m"] & (w > 0)
    dem = D["demand"][name][m]
    X = np.concatenate([dem[:, None], P3.onehot(D["kind"][m], TK.KINDS), P3.controls(D, m, freq=True)], 1)
    b = P3.ols(a[m], X, w[m])
    return {"demand": b[0], "demand_per_sd": b[0] * dem.std(), "freq_top_minus_bottom": b[-1]}


def main(n_boot):
    D, idx50 = setup()
    rng = np.random.default_rng(0)
    out = {"final": {}, "cross": {}, "trajectory": {}, "demand": {}}
    finals = {n: (load_loss(n, FINAL), load_loss(SEED1[n], FINAL)) for n in TEST_MODELS}
    for n in TEST_MODELS:
        y0, y1 = finals[n]
        out["final"][n] = boot_dict(lambda w: decompose(D, y0, y1, w), D, n_boot, rng)
        a = (residual(D, y0, 0) + residual(D, y1, 1)) / 2
        out["demand"][n] = boot_dict(lambda w: demand_fit(D, a, n, w), D, n_boot, rng)
        f = out["final"][n]
        print(f"{n}: path {f['path_share']['est']:.3f}, systematic {f['systematic_share']['est']:.3f} "
              f"[{f['systematic_share']['lo']:.3f}, {f['systematic_share']['hi']:.3f}], noise {f['noise_share']['est']:.3f}; "
              f"runs agree r={f['corr_runs']['est']:.2f}; demand {out['demand'][n]['demand']['est']:+.3f} "
              f"[{out['demand'][n]['demand']['lo']:+.3f}, {out['demand'][n]['demand']['hi']:+.3f}]", flush=True)
    for i, a_ in enumerate(TEST_MODELS):
        for b_ in TEST_MODELS[i + 1:]:
            ya0, yb1 = finals[a_][0], finals[b_][1]
            yb0, ya1 = finals[b_][0], finals[a_][1]
            out["cross"][f"{a_} x {b_}"] = boot_dict(
                lambda w: {"corr": (cross_corr(D, ya0, yb1, w) + cross_corr(D, yb0, ya1, w)) / 2}, D, n_boot, rng)["corr"]
    for n in TEST_MODELS:
        rows = {}
        for s in OWN_GRID:
            if not (loss_path(n, "test", s).exists() and loss_path(SEED1[n], "test", s).exists()):
                continue
            y0, y1 = load_loss(n, s), load_loss(SEED1[n], s)
            if residual(D, y0, 0) is None or residual(D, y1, 1) is None:
                continue
            rows[s] = boot_dict(lambda w: decompose(D, y0, y1, w), D, max(n_boot // 5, 50), rng)
            rows[s]["mean_loss"] = {"est": float((y0.mean() + y1.mean()) / 2), "lo": 0.0, "hi": 0.0}
        out["trajectory"][n] = rows
    out["checks"] = checks(out)
    (RES / "outcomes_i.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["checks"], indent=1))
    figure(out)


def checks(out):
    F, C, Dm = out["final"], out["cross"], out["demand"]
    c = {"I1": {n: F[n]["systematic_share"]["lo"] > 0 and 0.05 <= F[n]["systematic_share"]["est"] <= 0.30
                for n in ["pythia-31m", "pythia-70m"]}}
    within = {n: F[n]["corr_runs"]["est"] for n in TEST_MODELS}
    c["I2"] = {}
    for a, b in [("pythia-31m", "pythia-70m"), ("pythia-70m", "pythia-160m")]:
        x = C[f"{a} x {b}"]
        c["I2"][f"{a} x {b}"] = x["lo"] > 0 and x["est"] >= 0.5 * min(within[a], within[b])
    T = out["trajectory"]
    c["I3"] = {}
    for n in SIZES:
        if 4000 in T.get(n, {}) and FINAL in T.get(n, {}):
            c["I3"][n] = T[n][FINAL]["systematic_var"]["est"] >= 2 * T[n][4000]["systematic_var"]["est"]
    c["I4"] = {n: Dm[n]["demand"]["lo"] > 0 for n in SIZES}
    c["I5_replication"] = {n: Dm[n]["freq_top_minus_bottom"]["hi"] < 0 for n in SIZES}
    return c


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import AXIS, INK, INK2, RAMP, label
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw=dict(wspace=.28))
    ax = axs[0]
    for c, n in zip(RAMP, TEST_MODELS):
        rows = out["trajectory"].get(n, {})
        steps = sorted(int(s) for s in rows)
        if not steps:
            continue
        sys_ = [rows[s]["systematic_share"]["est"] if s in rows else rows[str(s)]["systematic_share"]["est"] for s in steps]
        ax.plot(steps, sys_, color=c, lw=2, marker="o", ms=4, mec="white", mew=.7, label=label(n))
    ax.set_xscale("log")
    ax.axhline(0, color=AXIS, lw=.8)
    ax.set_xlabel("Small model's own training step (log scale)")
    ax.set_ylabel("Systematic departure\n(share of the baseline's error)")
    ax.legend(fontsize=7.6, labelcolor=INK2, loc="upper left")
    ax.set_title("Departure from the 410m path shared by\ntwo independent training runs", loc="left", fontsize=8.8,
                 fontweight="semibold", color=INK, pad=6)
    ax = axs[1]
    F = out["final"]
    x = np.arange(len(TEST_MODELS))
    parts = [("path_share", "#257de0", "Universal path at its loss"), ("systematic_share", "#f47230", "Systematic departure"),
             ("noise_share", "#b9b9b9", "Training-run noise")]
    bottom = np.zeros(len(x))
    for key, col, lab in parts:
        v = np.array([max(F[n][key]["est"], 0) for n in TEST_MODELS])
        ax.bar(x, v, bottom=bottom, color=col, width=.6, label=lab, edgecolor="white", linewidth=1.2)
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels([n.split("-")[1] for n in TEST_MODELS])
    ax.set_ylabel("Share of the baseline's per-token error")
    ax.legend(fontsize=7.6, labelcolor=INK2, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3, handlelength=1.2,
              columnspacing=.9)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_title("At the end of training", loc="left", fontsize=8.8, fontweight="semibold", color=INK, pad=6)
    fig.savefig(FIG / "pythia_departure.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote pythia_departure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    main(ap.parse_args().boot)

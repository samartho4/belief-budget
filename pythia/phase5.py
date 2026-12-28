"""Do training runs remember what they learned early? (PREREG.md, Addendum J)

    python pythia/phase5.py [--boot 300]

For each size, the per-token difference between its two training runs (original and PolyPythias seed 1) is
taken at every step that both have scored, after removing the difference of the means. Persistence at step t is
the correlation, over tokens, between the difference at step t and the difference at the end of training.
High persistence from early steps on means a run's own early learning is still visible at the end (lock-in).
Tokens: gains above 1 nat in both 410m runs; intervals resample the 76 documents, the same draws for all sizes.

Outputs: results/pythia/outcomes_j.json, figures/pythia_lockin.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
import rules as R  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import FIG, FINAL, RES, REF, TEST_MODELS, scored_steps  # noqa: E402

FAMILIES = TEST_MODELS + [REF]
KEY_STEPS = [4000, 64000]


def runs(name):
    return name, name + "-seed1"


def common_steps(name):
    a, b = runs(name)
    return sorted(set(scored_steps(a, "test")) & set(scored_steps(b, "test")))


def corr_w(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def diffs(D, name, path_corrected=False, decalibrate=False):
    """Per-token difference between the two runs at each common step (means removed), restricted to D['m']."""
    a, b = runs(name)
    out = {}
    for s in common_steps(name):
        ya, yb = load_loss(a, s), load_loss(b, s)
        if path_corrected:
            la = R.learned_first(D["traj"], ya.mean(), np.ones_like(ya))[0]
            lb = R.learned_first(D["traj"], yb.mean(), np.ones_like(yb))[0]
            if la is None or lb is None:
                continue
            d = (ya - la) - (yb - lb)
        else:
            d = (ya - ya.mean()) - (yb - yb.mean())
        d = d[D["m"]]
        if decalibrate:
            # remove the part of the difference that is linear in how hard the token is at this step
            # (one run being more or less confident overall)
            avg = ((ya + yb) / 2)[D["m"]]
            avg = avg - avg.mean()
            d = d - avg * (d @ avg) / (avg @ avg)
        out[s] = d
    return out


def persistence(dd, w):
    fin = dd[FINAL]
    return {s: corr_w(v, fin, w) for s, v in dd.items() if s != FINAL}


def main(n_boot):
    D, _ = P3.setup()
    doc = D["doc"][D["m"]]
    ndoc = int(D["doc"].max()) + 1
    rng = np.random.default_rng(0)
    dd = {n: diffs(D, n) for n in FAMILIES}
    ddp = {n: diffs(D, n, path_corrected=True) for n in TEST_MODELS}
    ddc = {n: diffs(D, n, decalibrate=True) for n in FAMILIES}
    ones = np.ones(len(doc))
    est = {n: persistence(dd[n], ones) for n in FAMILIES}
    est_p = {n: persistence(ddp[n], ones) for n in TEST_MODELS}
    est_c = {n: persistence(ddc[n], ones) for n in FAMILIES}
    reps = {n: {s: [] for s in est[n]} for n in FAMILIES}
    diff_reps = {"14m-160m": [], "14m-410m": []}
    for _ in range(n_boot):
        cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
        w = cnt[doc]
        e = {n: persistence(dd[n], w) for n in FAMILIES}
        for n in FAMILIES:
            for s in reps[n]:
                reps[n][s].append(e[n][s])
        diff_reps["14m-160m"].append(e["pythia-14m"][4000] - e["pythia-160m"][4000])
        diff_reps["14m-410m"].append(e["pythia-14m"][4000] - e[REF][4000])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    out = {"persistence": {n: {int(s): {"est": float(v), "ci": ci(reps[n][s])} for s, v in est[n].items()} for n in FAMILIES},
           "persistence_path_corrected": {n: {int(s): float(v) for s, v in est_p[n].items()} for n in TEST_MODELS},
           "persistence_decalibrated": {n: {int(s): float(v) for s, v in est_c[n].items()} for n in FAMILIES},
           "differences": {k: {"est": float(np.mean(v)), "ci": ci(v)} for k, v in diff_reps.items()},
           "steps": {n: [int(s) for s in common_steps(n)] for n in FAMILIES}}
    out["checks"] = checks(out)
    (RES / "outcomes_j.json").write_text(json.dumps(out, indent=1))
    for n in FAMILIES:
        print(n, {s: round(v["est"], 3) for s, v in out["persistence"][n].items()})
    print(json.dumps(out["checks"], indent=1))
    figure(out)


def checks(out):
    P = out["persistence"]
    c = {"J1": {n: P[n][4000]["est"] > 0.3 and P[n][4000]["ci"][0] > 0 for n in TEST_MODELS if 4000 in P[n]}}
    c["J2_pairs"] = {k: v["ci"][0] > 0 for k, v in out["differences"].items()}
    order = [P[n][4000]["est"] for n in FAMILIES if 4000 in P[n]]
    inversions = sum(1 for i in range(len(order)) for j in range(i + 1, len(order)) if order[j] > order[i])
    c["J2_inversions"] = inversions
    c["J2"] = all(c["J2_pairs"].values()) and inversions <= 1
    c["J3"] = {n: P[n][4000]["est"] >= 0.5 * P[n][64000]["est"] for n in ["pythia-14m", "pythia-31m"]
               if 4000 in P[n] and 64000 in P[n]}
    return c


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import AXIS, INK, INK2
    cols = ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for c, n in zip(cols, FAMILIES):
        P = out["persistence"][n]
        steps = sorted(P)
        if not steps:
            continue
        y = [P[s]["est"] for s in steps]
        ax.plot(steps, y, color=c, lw=2, marker="o", ms=4, mec="white", mew=.7, zorder=3)
        ax.fill_between(steps, [P[s]["ci"][0] for s in steps], [P[s]["ci"][1] for s in steps], color=c, alpha=.12, lw=0)
        ax.annotate(n.split("-")[1], (steps[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.2, color=INK2, fontweight="semibold")
    ax.set_xscale("log")
    ax.axhline(0, color=AXIS, lw=.8)
    ax.set_ylim(-.05, 1.02)
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Correlation with the difference\nat the end of training")
    ax.set_title("How much of the per-token difference between two training runs\nis already there at each step",
                 loc="left", fontsize=8.8, fontweight="semibold", color=INK, pad=6)
    fig.savefig(FIG / "pythia_lockin.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote pythia_lockin")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    main(ap.parse_args().boot)

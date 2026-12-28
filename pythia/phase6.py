"""Does the starting point leave a lasting mark? (PREREG.md, Addendum K)

    python pythia/phase6.py [--boot 300] [--synthetic]

PolyPythias has 160m runs that start from exactly the original run's weights but see the data in a different
order (data-seed 1-3; and weight-seed 1-3, which despite the name were reset to the original's weights before
the first update, see DECISIONS.md). Runs with seeds 1-9 differ in both the start and the data order.

Disagreement of two runs = half the variance, over tokens, of the difference of their per-token losses (means
removed). If the starting point left a lasting mark, runs that share it would disagree less at the end than runs
that do not. Lasting share of the start = 1 - (mean disagreement of same-start pairs) / (mean disagreement of
different-start pairs). Tokens: gains above 1 nat in both 410m runs; intervals resample the 76 documents.

Outputs: results/pythia/outcomes_k.json, figures/pythia_start.png.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
from common import FIG, FINAL, RES, scored_steps  # noqa: E402

SAME = ["pythia-160m", "pythia-160m-data-seed1", "pythia-160m-data-seed2", "pythia-160m-weight-seed1"]
DIFF = ["pythia-160m-seed1", "pythia-160m-seed2"]
PAIR_SAME = list(itertools.combinations(SAME, 2))
PAIR_DIFF = [(a, b) for a in SAME for b in DIFF] + [tuple(DIFF)]
COURSE = ("pythia-160m", "pythia-160m-data-seed1", "pythia-160m-seed1")  # one same-start and one different-start pair
STEPS = [128, 512, 2000, 8000, 32000, 64000]

_cache = {}


def loader(synthetic, n_tok):
    if not synthetic:
        from analyse import load_loss

        def get(name, step):
            k = (name, step)
            if k not in _cache:
                _cache[k] = load_loss(name, step)
            return _cache[k]
        return get
    # Synthetic check of the estimator: a shared path, a lasting mark of the start worth 0.15 of the
    # disagreement, and run noise that turns over between steps.
    rng = np.random.default_rng(1)
    path = rng.gamma(2, 1.5, n_tok)
    start = {s: rng.normal(0, np.sqrt(0.15 * 0.5), n_tok) for s in ["orig", "s1", "s2"]}
    lasting = {r: rng.normal(0, np.sqrt(0.85 * 0.5 * 0.6), n_tok) for r in SAME + DIFF}

    def get(name, step):
        k = (name, step)
        if k not in _cache:
            s = "orig" if name in SAME else ("s1" if name.endswith("seed1") else "s2")
            fresh = np.random.default_rng(abs(hash(k)) % 2**32).normal(0, np.sqrt(0.85 * 0.5 * 0.4), n_tok)
            _cache[k] = path + start[s] + lasting[name] + fresh
        return _cache[k]
    return get


def wvar(x, w):
    w = w / w.sum()
    m = (w * x).sum()
    return (w * (x - m) ** 2).sum()


def corr_w(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def have(name, step, synthetic):
    return synthetic or step in scored_steps(name, "test")


def stats(get, m, w, synthetic):
    """Everything that is resampled: disagreements at the end, the lasting share, the time course."""
    out = {}
    d = {p: wvar(get(p[0], FINAL)[m] - get(p[1], FINAL)[m], w) / 2 for p in PAIR_SAME + PAIR_DIFF
         if have(p[0], FINAL, synthetic) and have(p[1], FINAL, synthetic)}
    same = [d[p] for p in PAIR_SAME if p in d]
    diff = [d[p] for p in PAIR_DIFF if p in d]
    out["d_same"], out["d_diff"] = float(np.mean(same)), float(np.mean(diff))
    out["lasting_share"] = 1 - out["d_same"] / out["d_diff"]
    out["pairs"] = {f"{a}|{b}": float(v) for (a, b), v in d.items()}
    o, ds, s1 = COURSE
    fin_same = get(o, FINAL)[m] - get(ds, FINAL)[m]
    fin_diff = get(o, FINAL)[m] - get(s1, FINAL)[m]
    out["ratio"], out["p_same"], out["p_diff"] = {}, {}, {}
    for st in STEPS:
        if not all(have(r, st, synthetic) for r in COURSE):
            continue
        a, b, c = get(o, st)[m], get(ds, st)[m], get(s1, st)[m]
        out["ratio"][st] = float(wvar(a - b, w) / wvar(a - c, w))
        out["p_same"][st] = float(corr_w(a - b, fin_same, w))
        out["p_diff"][st] = float(corr_w(a - c, fin_diff, w))
    return out


def main(n_boot, synthetic):
    D, _ = P3.setup()
    m = D["m"]
    get = loader(synthetic, len(D["u"]))
    doc = D["doc"][m]
    ndoc = int(D["doc"].max()) + 1
    est = stats(get, m, np.ones(m.sum()), synthetic)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
        boots.append(stats(get, m, cnt[doc], synthetic))

    def ci(f):
        v = np.array([f(b) for b in boots])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    res = {"estimate": est, "ci": {
        "lasting_share": ci(lambda b: b["lasting_share"]), "d_same": ci(lambda b: b["d_same"]),
        "d_diff": ci(lambda b: b["d_diff"]),
        "ratio": {st: ci(lambda b, st=st: b["ratio"][st]) for st in est["ratio"]},
        "p_same": {st: ci(lambda b, st=st: b["p_same"][st]) for st in est["p_same"]},
        "p_diff": {st: ci(lambda b, st=st: b["p_diff"][st]) for st in est["p_diff"]}},
        "means": {r: float(get(r, FINAL)[m].mean()) for r in SAME + DIFF if have(r, FINAL, synthetic)},
        "robustness": robustness(D, get, synthetic)}
    res["checks"] = checks(res)
    print(json.dumps({k: res[k] for k in ["checks", "means"]}, indent=1))
    print(f"lasting share {est['lasting_share']:.3f} {res['ci']['lasting_share']}  same {est['d_same']:.3f} "
          f"diff {est['d_diff']:.3f}")
    for st in est["ratio"]:
        print(f"  step {st}: same/diff disagreement {est['ratio'][st]:.2f}  persistence same "
              f"{est['p_same'][st]:.2f} diff {est['p_diff'][st]:.2f}")
    if synthetic:
        print("synthetic: true lasting share 0.15")
        return
    (RES / "outcomes_k.json").write_text(json.dumps(res, indent=1))
    figure(res)


def robustness(D, get, synthetic):
    out = {}
    for name, mask in [("without_doc37", D["m"] & (D["doc"] != 37)), ("all_tokens", np.ones_like(D["m"]))]:
        e = stats(get, mask, np.ones(mask.sum()), synthetic)
        out[name] = {"lasting_share": e["lasting_share"], "d_same": e["d_same"], "d_diff": e["d_diff"]}
    out["without_weight_seed1"] = without_ws1(D, get, synthetic)
    return out


def without_ws1(D, get, synthetic, n_boot=300):
    """Added after seeing the results (DECISIONS.md, D54): weight-seed 1 ends 0.07 nats worse than every other
    160m run and disagrees with each about twice as much, and it sits in 3 of the 6 same-start pairs but only 2 of
    the 9 other-start pairs. The same lasting share, with every pair that involves it left out."""
    global PAIR_SAME, PAIR_DIFF
    keep_s, keep_d = PAIR_SAME, PAIR_DIFF
    ws = "pythia-160m-weight-seed1"
    PAIR_SAME = [p for p in keep_s if ws not in p]
    PAIR_DIFF = [p for p in keep_d if ws not in p]
    try:
        m = D["m"]
        doc = D["doc"][m]
        ndoc = int(D["doc"].max()) + 1
        est = stats(get, m, np.ones(m.sum()), synthetic)
        rng = np.random.default_rng(1)
        v = []
        for _ in range(n_boot):
            cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
            v.append(stats(get, m, cnt[doc], synthetic)["lasting_share"])
        return {"lasting_share": est["lasting_share"], "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "d_same": est["d_same"], "d_diff": est["d_diff"], "n_same": len(PAIR_SAME), "n_diff": len(PAIR_DIFF)}
    finally:
        PAIR_SAME, PAIR_DIFF = keep_s, keep_d


def checks(res):
    e, c = res["estimate"], res["ci"]
    out = {"K1": bool(e["lasting_share"] < 0.10 and c["lasting_share"][1] < 0.20)}
    out["K2"] = bool(e["ratio"].get(2000, 0) >= 0.8) if 2000 in e["ratio"] else None
    out["K3"] = (bool(abs(e["p_same"][32000] - e["p_diff"][32000]) < 0.15) if 32000 in e["p_same"] else None)
    return out


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if "Inter" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    e, c = res["estimate"], res["ci"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    # left: disagreement of every pair at the end
    same = [v for k, v in e["pairs"].items() if tuple(k.split("|")) in PAIR_SAME]
    diff = [v for k, v in e["pairs"].items() if tuple(k.split("|")) in PAIR_DIFF]
    a1.scatter(np.full(len(same), 0) + np.linspace(-0.12, 0.12, len(same)), same, s=36, color="#257de0", zorder=3,
               edgecolor="white", linewidth=1)
    a1.scatter(np.full(len(diff), 1) + np.linspace(-0.12, 0.12, len(diff)), diff, s=36, color="#f47230", zorder=3,
               edgecolor="white", linewidth=1)
    for x, v, col in [(0, e["d_same"], "#257de0"), (1, e["d_diff"], "#f47230")]:
        a1.hlines(v, x - 0.25, x + 0.25, color=col, linewidth=2)
    a1.set_xticks([0, 1], ["same start,\nother data order", "other start,\nother data order"])
    a1.set_xlim(-0.6, 1.6)
    a1.set_ylim(0, max(same + diff) * 1.15)
    a1.set_ylabel("disagreement at the end (nats²)")
    a1.set_title("Pairs of 160m runs", loc="left", fontsize=10)
    # right: same/different-start ratio along training
    st = sorted(e["ratio"])
    if st:
        r = [e["ratio"][s] for s in st]
        lo_, hi_ = [c["ratio"][s][0] for s in st], [c["ratio"][s][1] for s in st]
        a2.fill_between(st, lo_, hi_, color="#84b9f3", alpha=0.35, linewidth=0)
        a2.plot(st, r, color="#1b64be", linewidth=2, marker="o", markersize=5)
        a2.axhline(1, color="#888888", linewidth=1, linestyle=(0, (3, 3)))
        a2.set_xscale("log")
        a2.set_ylim(0, 1.25)
        a2.set_xlabel("training step")
        a2.set_ylabel("same-start / other-start disagreement")
        a2.set_title("How long the shared start is remembered", loc="left", fontsize=10)
        a2.minorticks_off()
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "pythia_start.png", dpi=200)
    print("wrote pythia_start")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    main(a.boot, a.synthetic)

"""What small language models give up (PREREG.md, Addendum H).

    python pythia/phase3.py [--boot 500]

Inputs: the per-token losses already scored (results/pythia/loss), the 410m model's losses with the context cut
to 64-127 tokens (results/pythia/loss_window), and the token kinds of pythia/tokens.py.
Outputs: results/pythia/outcomes_h.json and figures/pythia_kinds.png.

Residual of a small model = its loss minus the learned-first prediction (Pythia-410m at the matched mean loss).
Drift = its change from its own step 4,000 to the end, minus the change the 410m path predicts between the same
two mean losses. Both are regressed on token kind with fixed effects for gain decile, learning-time bin, Pile
domain and target-frequency tercile, on tokens with gains above 1 nat in both 410m runs; intervals resample the
76 documents.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules as R  # noqa: E402
import tokens as TK  # noqa: E402
from analyse import build, load_loss, retention, t50  # noqa: E402
from common import FIG, FINAL, REF, RES, TEST_MODELS  # noqa: E402
from common import window_path  # noqa: E402  (not from score: keeps torch out of the analyses)

E_STEP = 4000
GROUPS = ["knowledge", "skill", "other"]


def setup():
    D = build()
    idx50 = t50(D)
    toks = np.load(RES / "text.npz")["test_tokens"]
    kpath = RES / "kinds.npy"
    if kpath.exists():
        kinds = np.load(kpath, allow_pickle=True)
    else:
        kinds = TK.kinds(toks, D["copyable"])
        np.save(kpath, kinds)
    D["kind"] = kinds
    D["group"] = np.array([TK.GROUP[k] for k in kinds])
    short = np.load(window_path(REF, "test", FINAL)).reshape(-1).astype(np.float64)
    D["lr"] = short - D["ref_final"]
    D["lr_nc"] = (~D["copyable"]) & (D["lr"] > 0.5)
    uni = np.load(RES / "counts.npz")["unigram"]
    D["freq"] = uni[toks[:, 1:].reshape(-1)].astype(np.float64)
    D["m"] = (D["g"] > 1) & ((D["u"] - D["ref2_final"]) > 1)
    st = D["steps"][idx50]
    D["tbin"] = np.where(st <= 1000, 0, np.where(st <= 2000, 1, 2))
    ii = np.flatnonzero(D["m"])
    g2 = D["u"] - D["ref2_final"]
    dec = np.full(len(g2), -1)
    dec[ii] = np.digitize(g2[ii], np.quantile(g2[ii], np.linspace(0, 1, 11)[1:-1]))
    D["gdec"] = dec
    fq = np.full(len(g2), -1)
    fq[ii] = np.digitize(D["freq"][ii], np.quantile(D["freq"][ii], [1 / 3, 2 / 3]))
    D["fter"] = fq
    return D, idx50


def composition(D, idx50):
    st = D["steps"][idx50]
    m = D["m"]
    early, late = m & (st <= 1000), m & (st >= 3000)
    res = {"n_early": int(early.sum()), "n_late": int(late.sum()), "share_early": {}, "share_late": {}, "ratio": {}}
    for k in TK.KINDS:
        se, sl = float((D["kind"][early] == k).mean()), float((D["kind"][late] == k).mean())
        res["share_early"][k], res["share_late"][k] = se, sl
        res["ratio"][k] = sl / se if se > 0 else None
    se, sl = float(D["lr_nc"][early].mean()), float(D["lr_nc"][late].mean())
    res["share_early"]["long_range"], res["share_late"]["long_range"] = se, sl
    res["ratio"]["long_range"] = sl / se if se > 0 else None
    return res


def onehot(lab, levels):
    return np.stack([(lab == lv).astype(float) for lv in levels], 1)


def controls(D, mask, freq=False):
    cols = [onehot(D["gdec"][mask], range(1, 10)), onehot(D["tbin"][mask], [1, 2]),
            onehot(D["domain"][mask], sorted(set(D["domain"][mask].tolist()))[1:])]
    if freq:
        cols.append(onehot(D["fter"][mask], [1, 2]))
    return np.concatenate(cols, 1)


def ols(y, X, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def fit(D, target, w, design):
    """Returns the named coefficients of interest for one weighting of the tokens."""
    m = D["m"] & (w > 0)
    y = target[m]
    ww = w[m]
    out = {}
    if "group" in design:
        Xg = onehot(D["group"][m], GROUPS)
        X = np.concatenate([Xg, controls(D, m, freq=design.get("freq", False))], 1)
        b = ols(y, X, ww)
        out["knowledge_minus_skill"] = b[0] - b[1]
        if design.get("freq", False):
            out["freq_top_minus_bottom"] = b[-1]
    if "kind" in design:
        Xk = onehot(D["kind"][m], TK.KINDS)
        X = np.concatenate([Xk, D["lr_nc"][m, None].astype(float), controls(D, m, freq=design.get("freq", False))], 1)
        b = ols(y, X, ww)
        base = b[TK.KINDS.index("word")]
        for i, k in enumerate(TK.KINDS):
            out[f"kind_{k}"] = b[i] - base
        out["long_range"] = b[len(TK.KINDS)]
    return out


def boot(D, target, design, n, rng):
    est = fit(D, target, np.ones(len(target)), design)
    ndoc = int(D["doc"].max()) + 1
    reps = {k: [] for k in est}
    for _ in range(n):
        cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
        e = fit(D, target, cnt[D["doc"]], design)
        for k in reps:
            reps[k].append(e[k])
    return {k: {"est": float(v), "lo": float(np.percentile(reps[k], 2.5)), "hi": float(np.percentile(reps[k], 97.5))}
            for k, v in est.items()}


def main(n_boot):
    D, idx50 = setup()
    rng = np.random.default_rng(0)
    out = {"composition": composition(D, idx50), "models": {},
           "n_tokens": int(D["m"].sum()),
           "kind_counts": {k: int((D["kind"][D["m"]] == k).sum()) for k in TK.KINDS},
           "long_range_count": int(D["lr_nc"][D["m"]].sum())}
    ones = None
    for name in TEST_MODELS:
        y = load_loss(name, FINAL)
        ones = np.ones_like(y)
        lf = R.learned_first(D["traj"], y.mean(), ones)[0]
        resid = y - lf
        res = {"end": boot(D, resid, {"group": True, "kind": True, "freq": True}, n_boot, rng)}
        ye = load_loss(name, E_STEP)
        lfe = R.learned_first(D["traj"], ye.mean(), ones)[0]
        if lfe is not None:
            drift = (y - ye) - (lf - lfe)
            res["drift"] = boot(D, drift, {"group": True, "freq": True}, n_boot, rng)
        ref2 = D["ref2_final"]
        res["retention"] = {k: {"small": retention(D, y, ref2, D["m"] & (D["kind"] == k)),
                                "learned_first": retention(D, lf, ref2, D["m"] & (D["kind"] == k))} for k in TK.KINDS}
        res["retention"]["long_range"] = {"small": retention(D, y, ref2, D["m"] & D["lr_nc"]),
                                          "learned_first": retention(D, lf, ref2, D["m"] & D["lr_nc"])}
        wpath = window_path(name, "test", FINAL)
        if wpath.exists():
            ys = np.load(wpath).reshape(-1).astype(np.float64)
            sel = D["m"] & D["lr_nc"]
            res["context_use"] = {"long_range_gain_small": float((ys - y)[sel].mean()),
                                  "long_range_gain_410m": float(D["lr"][sel].mean()),
                                  "copy_gain_small": float((ys - y)[D["m"] & D["copyable"]].mean()),
                                  "copy_gain_410m": float(D["lr"][D["m"] & D["copyable"]].mean())}
        out["models"][name] = res
        e = res["end"]
        print(name, "end: knowledge-skill %.3f [%.3f, %.3f]; long-range %.3f [%.3f, %.3f]" % (
            e["knowledge_minus_skill"]["est"], e["knowledge_minus_skill"]["lo"], e["knowledge_minus_skill"]["hi"],
            e["long_range"]["est"], e["long_range"]["lo"], e["long_range"]["hi"]), flush=True)
    # Added after seeing the results: long-range tokens are selected with the main 410m run, so its quirks could
    # inflate the residual. Repeat with learned first taken from the independent 410m run (own random stream).
    rng2 = np.random.default_rng(5)
    for name in TEST_MODELS:
        y = load_loss(name, FINAL)
        lf2 = R.learned_first(D["traj2"], y.mean(), np.ones_like(y))[0]
        out["models"][name]["long_range_independent_reference"] = boot(D, y - lf2, {"kind": True, "freq": True},
                                                                      200, rng2)["long_range"]
    out["checks"] = checks(out)
    (RES / "outcomes_h.json").write_text(json.dumps(out, indent=1))
    figure(out)
    print(json.dumps(out["checks"], indent=1))


def above(x):
    return x["lo"] > 0


def below(x):
    return x["hi"] < 0


def checks(out):
    r = out["composition"]["ratio"]
    M = out["models"]
    c = {"H1": {"name": r["name"] >= 1.5, "number": r["number"] >= 1.5, "function": r["function"] <= 2 / 3,
                "piece": r["piece"] <= 2 / 3, "long_range": r["long_range"] >= 1.5}}
    c["H2"] = {n: above(M[n]["end"]["knowledge_minus_skill"]) for n in ["pythia-31m", "pythia-70m", "pythia-160m"]}
    c["H3"] = {n: above(M[n]["end"]["long_range"]) for n in TEST_MODELS}
    c["H4"] = {n: above(M[n]["drift"]["knowledge_minus_skill"]) for n in ["pythia-31m", "pythia-70m", "pythia-160m"]
               if "drift" in M[n]}
    c["H5"] = {n: below(M[n]["drift"]["freq_top_minus_bottom"]) for n in ["pythia-70m", "pythia-160m"]
               if "drift" in M[n]}
    return c


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from figures import AXIS, BLUE, INK, INK2, RAMP, label
    names = {"copy": "Copy from earlier in the text", "number": "Numbers", "piece": "Word pieces",
             "name": "Names (capitalised, mid-sentence)", "function": "Function words", "word": "Other words",
             "symbol": "Symbols and punctuation", "long_range": "Needs context beyond 64 tokens (not copying)"}
    ratio = out["composition"]["ratio"]
    order = sorted(names, key=lambda k: ratio[k])
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=.08), sharey=True)
    y = np.arange(len(order))
    ax = axs[0]
    ax.axvline(1, color=AXIS, lw=1, zorder=1)
    ax.scatter([ratio[k] for k in order], y, s=34, color=BLUE, zorder=3, edgecolor="white", linewidth=.8)
    for yi, k in zip(y, order):
        ax.text(ratio[k] * 1.08, yi, f"{ratio[k]:.2f}\u00d7", va="center", fontsize=7.8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(.08, 7)
    ax.set_xticks([.125, .25, .5, 1, 2, 4])
    ax.set_xticklabels(["\u215b", "\u00bc", "\u00bd", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in order], fontsize=8.4, color=INK)
    ax.set_title("Share among tokens the 410m learned late,\nrelative to tokens it learned early", loc="left",
                 fontsize=8.8, fontweight="semibold", color=INK, pad=6)
    ax.grid(axis="y", visible=False)
    ax = axs[1]
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    have = [n for n in TEST_MODELS if n in out["models"]]
    off = np.linspace(-.27, .27, len(have))
    for c, n, o in zip(RAMP, have, off):
        e = out["models"][n]["end"]
        for yi, k in zip(y, order):
            key = "long_range" if k == "long_range" else f"kind_{k}"
            if k == "word":
                if n == have[0]:
                    ax.text(0, yi, " reference", va="center", ha="left", fontsize=7.6, color=INK2)
                continue
            if key not in e:
                continue
            v = e[key]
            ax.plot([v["lo"], v["hi"]], [yi + o, yi + o], color=c, lw=1.1, zorder=2)
            ax.scatter([v["est"]], [yi + o], s=18, color=c, zorder=3, edgecolor="white", linewidth=.6,
                       label=label(n) if yi == y[0] else None)
    ax.set_title("Extra loss beyond what learned first predicts\n(nats per token, compared with other words)",
                 loc="left", fontsize=8.8, fontweight="semibold", color=INK, pad=6)
    ax.grid(axis="y", visible=False)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=len(lab), fontsize=7.6, labelcolor=INK2,
              handletextpad=.2, columnspacing=1.0, borderaxespad=0)
    fig.supxlabel("Left: late = half-learned after step 2,000, early = by step 1,000. Right: 95% intervals from "
                  "resampling documents; right of 0 = the small model loses more than learned first predicts.",
                  fontsize=7.8, color=INK2, y=-.12)
    fig.savefig(FIG / "pythia_kinds.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote pythia_kinds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.figure_only:
        figure(json.loads((RES / "outcomes_h.json").read_text()))
    else:
        main(a.boot)

"""All report figures, drawn from results/ only.  usage: python figures.py [name ...]"""
import collections, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from score import load, predictions, rd_at, tournament, table, NAMES, half_times

FIG = os.path.join(spec.RES, "..", "figures"); os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
                     "savefig.dpi": 220, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.12); plt.close(fig); print("wrote", name)


def title(ax, t, sub=None, y=1.0):
    ax.text(0, y + (0.105 if sub else 0.04), t, transform=ax.transAxes, fontsize=10.5, fontweight="semibold", color=INK, va="bottom")
    if sub: ax.text(0, y + 0.03, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def sharing():
    of = json.load(open(os.path.join(spec.RES, "one_filter.json"))); P = predictions(); g = collections.defaultdict(list)
    for r in load("share"): g[(r["tags"]["arm"], r["tags"]["pair"])].append(min(r["final"]["retention"]))
    x = np.array([o["memory"][0] / o["memory"][1] for o in of]); rng = np.random.default_rng(1)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, gridspec_kw=dict(width_ratios=[1.45, 1], wspace=.07)); ax = axs[0]
    ax.plot(x, [min(o["best"]["retention"]) for o in of], color=BLUE, lw=2, zorder=3, label="Limit with one filter for the whole stream")
    ax.plot(x, [min(P[f"share{i}"]["widths"]["1"]["best_code"]["retention"]) for i in range(9)], color=ORANGE, lw=2, zorder=3, label="Best code if only the output is limited")
    for arm, c, dx, lab in (("stream1", BLUE, .965, "Transformers, 1-number stream"), ("stream8_rank1", ORANGE, 1.035, "Transformers, 8 numbers read out through 1")):
        X = np.concatenate([[xi * dx] * len(g[(arm, i)]) for i, xi in enumerate(x)]); Y = np.concatenate([g[(arm, i)] for i in range(9)])
        ax.scatter(X * np.exp(rng.normal(0, .012, len(X))), Y, s=24, color=c, edgecolor="white", linewidth=.8, zorder=4, label=lab)
    ax.set_title("Trained from scratch", loc="left", fontsize=9.5, fontweight="semibold", color=INK, pad=6)
    ax.set_ylabel("Retention of the weaker belief"); h, l = ax.get_legend_handles_labels()
    ax = axs[1]; f = [r for r in load("from_shared")]
    ok = {(r["tags"]["L"], r["seed"]) for r in f if r["tags"]["pair"] == 0 and min(r["final"]["retention"]) > .3}      # models that were sharing at the switch
    ax.plot(x, [min(o["best"]["retention"]) for o in of], color=BLUE, lw=2, zorder=3)
    X, Y = np.array([(x[r["tags"]["pair"]], min(r["final"]["retention"])) for r in f if (r["tags"]["L"], r["seed"]) in ok]).T
    pts = ax.scatter(X * np.exp(rng.normal(0, .035, len(X))), Y, s=24, color=AQUA, edgecolor="white", linewidth=.8, zorder=4)
    ax.set_title("Memories changed after sharing was learned", loc="left", fontsize=9.5, fontweight="semibold", color=INK, pad=6)
    for ax, tk in zip(axs, ([1, 2, 3, 5, 10, 20], [1, 2, 3, 5, 10])):
        ax.set_xscale("log"); ax.set_xticks(tk); ax.set_xticklabels([f"{t}×" for t in tk]); ax.minorticks_off(); ax.grid(axis="x", visible=False)
        ax.set_ylim(-.025, .56); ax.set_yticks([0, .1, .2, .3, .4, .5])
    axs[1].set_xlim(.85, 15); fig.supxlabel("Memory of the longer-lived belief relative to the other", fontsize=9, color=INK2, y=-.03)
    o = [2, 0, 3, 1]; H = [h[i] for i in o] + [pts]; Lb = [l[i] for i in o] + ["Transformers that already shared, 1-number stream"]
    fig.legend(H, Lb, loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, fontsize=8.5, labelcolor=INK2, handlelength=1.6, columnspacing=1.6)
    save(fig, "sharing")


def scarcity():
    P = predictions()["dims_vs_bits"]; g = collections.defaultdict(list)
    for r in load("dims_vs_bits"): g[(r["name"], r["tags"].get("d", r["tags"].get("snr_")))].append(r["final"]["retention"])
    ch = collections.defaultdict(list)
    for c in json.load(open(os.path.join(spec.RES, "channel_optimum.json"))): ch[c["snr"]].append(c["retention"])
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    W = [1, 2, 3, 4, 6, 8]
    T = np.array([[0, 0]] + [P["widths"][str(d)]["best_code"]["retention"] for d in W] + [[1, 1]])
    from beliefbudget import ctrain as CT, theory as Th
    ev = CT.Evaluator(spec.dims_vs_bits(), spec.T, B=512, seed=4242)      # finer trade-off grid than the frozen one, for a smooth line
    ib = [Th.ib_curve(q.reshape(-1, q.shape[-1]), seed=k, betas=np.geomspace(400, 1.02, 160), iters=80) for k, q in enumerate(ev.ps)]
    R = np.array([[0, 0]] + [Th.rate_allocation(ib, total_value=f * ev.values.sum())["value"] / ev.values for f in np.linspace(.01, .99, 99)] + [[1, 1]])
    C = np.array([[0, 0]] + [np.mean(ch[k], 0) for k in sorted(ch)] + [[1, 1]])
    ax.plot(T[:, 1], T[:, 0], color=BLUE, lw=2, label="Theory: best d-number code", zorder=2)
    ax.plot(R[:, 1], R[:, 0], color=ORANGE, lw=2, label="Theory: rate–distortion", zorder=2)
    ax.plot(C[:, 1], C[:, 0], color=ORANGE, lw=1.3, dashes=(5, 3), label="Ideal one-position code for this noisy channel", zorder=2)
    lab = dict(fontsize=8, color=INK2)
    for d in W:
        Y = np.array(g[("dims", d)])
        if d == 1:
            odd = Y[Y[:, 0] < .5]; Y = Y[Y[:, 0] >= .5]
            ax.scatter(odd[:, 1], odd[:, 0], s=30, color=BLUE, edgecolor="white", lw=1, zorder=5)
            for o in odd: ax.annotate("1 (one model of five)", (o[1], o[0]), xytext=(7, 4), textcoords="offset points", **lab)
        m = Y.mean(0)
        ax.scatter(m[1], m[0], s=52, color=BLUE, edgecolor="white", lw=1.2, zorder=5, label="Transformers, narrow stream (width)" if d == 1 else None)
        ax.annotate(str(d), (m[1], m[0]), xytext=(0, 7), textcoords="offset points", ha="center", **lab)
    for q in (.5, 1, 2, 4, 8, 16, 32):
        if ("bits", q) not in g: continue
        m = np.mean(g[("bits", q)], 0)
        ax.scatter(m[1], m[0], s=52, color=ORANGE, edgecolor="white", lw=1.2, zorder=5, label="Transformers, noisy stream (signal-to-noise)" if q == .5 else None)
        ax.annotate(f"{q:g}", (m[1], m[0]), xytext=(-7, 5) if q < 8 else (8, -9), textcoords="offset points", ha="center", **lab)
    ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.1); ax.set_xticks(np.arange(0, 1.1, .2)); ax.set_yticks(np.arange(0, 1.1, .2))
    ax.set_xlabel("Retention of the 12-way belief (11 dimensions, few bits each)"); ax.set_ylabel("Retention of the 2-way belief (1 dimension)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=1, fontsize=8.5, labelcolor=INK2, handlelength=2.2)
    save(fig, "scarcity")


def staircase():
    P = json.load(open(os.path.join(spec.RES, "predictions_staircase.json"))); W = [1, 2, 3, 4, 5, 6, 7, 8]; K = len(P["values"])
    g = collections.defaultdict(list)
    for r in load("staircase"): g[r["tags"]["d"]].append(r["final"]["retention"])
    th = np.array([P["widths"][str(d)]["best_code"]["retention"] if d < 8 else [1] * K for d in W]).T
    ob = np.array([np.mean(g[d], 0) for d in W]).T
    fr = [np.mean([r["final"]["frac"] for r in load("staircase") if r["tags"]["d"] == d]) for d in W]
    rd = np.array([rd_at(P, f) for f in fr]).T
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True, gridspec_kw=dict(wspace=.09))
    for ax, M, t in zip(axs, (ob, th, rd), ("Transformers", "Best d-number code", "Rate–distortion")):
        im = ax.pcolormesh(np.arange(9) + .5, np.arange(K + 1) + .5, np.clip(M, 0, 1), cmap=SEQ, vmin=0, vmax=1, edgecolors="white", lw=1.6)
        ax.set_title(t, loc="left", fontsize=9.5, fontweight="semibold", color=INK, pad=6); ax.set_xticks(W); ax.grid(False); ax.invert_yaxis()
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_yticks(range(1, K + 1)); axs[0].set_yticklabels([f"{v:.2f}" for v in P["values"]]); axs[0].set_ylabel("Belief, by value (nats per token)")
    axs[1].set_xlabel("Width of the residual stream")
    cb = fig.colorbar(im, ax=axs, fraction=.022, pad=.015, ticks=[0, .5, 1]); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=8); cb.set_label("Retention", color=INK2, fontsize=8.5)
    save(fig, "staircase")


def currency():
    T = [table(tournament(e, e + "_wide")) for e in ("plain", "mixed")]
    order = sorted(T[0], key=lambda k: T[0][k]["by_process"] + T[1][k]["by_process"]); y = np.arange(len(order))[::-1]
    names = dict(NAMES, learned_first="Learned first by a wide model", best_code="Best d-number code", whole_dims="Same, whole dimensions only")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, gridspec_kw=dict(wspace=.06))
    for ax, t, tt in zip(axs, T, ("All beliefs easy to compute (24 processes)", "Some beliefs hard to compute (16 processes)")):
        for yi, k in zip(y, order):
            ax.barh(yi, t[k]["by_process"], height=.56, color=BLUE if k == "learned_first" else GRAY, zorder=2)
            ax.plot([t[k]["lo"], t[k]["hi"]], [yi, yi], color=INK, lw=1.1, zorder=3, solid_capstyle="butt")
            ax.text(t[k]["hi"] + .012, yi, f"{t[k]['by_process']:.2f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(tt, loc="left", fontsize=9.2, fontweight="semibold", color=INK, pad=6); ax.grid(axis="y", visible=False); ax.set_xlim(0, .58); ax.set_xticks([0, .1, .2, .3, .4, .5])
    axs[0].set_yticks(y); axs[0].set_yticklabels([names[k] for k in order], color=INK, fontsize=9)
    fig.supxlabel("Mean error in predicted retention (0 = perfect; lines: 95% intervals over processes)", fontsize=9, color=INK2, y=-.04)
    save(fig, "currency")


def contest():
    g = collections.defaultdict(list)
    for r in load("contest"): g[(r["name"], r["tags"]["hard"], r["tags"]["r"])].append(float(r["final"]["retention"][1] > r["final"]["retention"][0]))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[2.0, 1, 1], wspace=.12))
    for ax, nm, rs, tt in ((axs[0], "none", spec.E5_R, "Both learned together"), (axs[1], "fast_first", [1.2, 2.0, 3.0], "Fast belief first"), (axs[2], "slow_first", [1.2, 2.0, 3.0], "Slow belief first")):
        ax.axvline(1, color=INK2, lw=1.2, dashes=(5, 3), zorder=1)
        for hard, c, lab in ((False, BLUE, "Slow belief is easy to compute"), (True, ORANGE, "Slow belief is hard to compute")):
            y = np.array([100 * np.mean(g[(nm, hard, r)]) for r in rs]); off = 1.0 if nm == "none" else (.985 if hard else 1.015)
            ax.plot(np.array(rs) * off, y + (0 if nm == "none" else (-1.2 if hard else 1.2)), color=c, lw=2, marker="o", ms=6.5, mec="white", mew=1.2, label=lab, zorder=3 + (not hard), clip_on=False)
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_ylim(-4, 104); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="x", visible=False)
        ax.set_title(tt, loc="left", fontsize=9.5, fontweight="semibold", color=INK, pad=6)
    axs[0].set_xticks([.5, .7, 1, 1.5, 2, 3, 5]); axs[0].set_xticklabels(["½×", "0.7×", "1×", "1.5×", "2×", "3×", "5×"]); axs[0].set_xlim(.45, 5.6)
    for ax in axs[1:]: ax.set_xticks([1.2, 2, 3]); ax.set_xticklabels(["1.2×", "2×", "3×"]); ax.set_xlim(.93, 3.3)
    axs[0].annotate("equal value", (1, 100), xytext=(-5, -3), textcoords="offset points", ha="right", va="top", fontsize=8, color=INK2)
    axs[0].set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); axs[0].set_ylabel("Models that keep the slow belief"); fig.supxlabel("Value of the slow belief relative to the fast one", fontsize=9, color=INK2, y=-.045)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.1), ncol=2, fontsize=8.5, labelcolor=INK2)
    save(fig, "contest")


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in ("staircase", "currency", "scarcity", "sharing", "contest", "slack", "register") if n in globals()]
    for n in names: globals()[n]()

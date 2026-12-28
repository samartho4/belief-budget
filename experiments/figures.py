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
    fig, ax = plt.subplots(figsize=(6.9, 3.7))
    ax.plot(x, [min(o["best"]["retention"]) for o in of], color=BLUE, lw=2, zorder=3, label="Theory: one filter for the whole stream")
    ax.plot(x, [min(P[f"share{i}"]["widths"]["1"]["best_code"]["retention"]) for i in range(9)], color=ORANGE, lw=2, zorder=3, label="Theory: only the output is limited")
    for arm, c, dx, lab in (("stream1", BLUE, .965, "Transformers with a 1-number stream"), ("stream8_rank1", ORANGE, 1.035, "Transformers with 8 numbers, read out through 1")):
        X = np.concatenate([[xi * dx] * len(g[(arm, i)]) for i, xi in enumerate(x)]); Y = np.concatenate([g[(arm, i)] for i in range(9)])
        ax.scatter(X * np.exp(rng.normal(0, .012, len(X))), Y, s=26, color=c, edgecolor="white", linewidth=.8, zorder=4, label=lab, alpha=.9)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 20]); ax.set_xticklabels(["1×\n(equal)", "2×", "3×", "5×", "10×", "20×"]); ax.minorticks_off()
    ax.set_ylim(-.03, .6); ax.set_yticks([0, .1, .2, .3, .4, .5]); ax.set_xlabel("How much longer one belief’s memory is than the other’s"); ax.set_ylabel("Retention of the weaker belief"); ax.grid(axis="x", visible=False)
    h, l = ax.get_legend_handles_labels(); o = [2, 0, 3, 1]
    ax.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=8.5, labelcolor=INK2, handlelength=1.6, columnspacing=1.6)
    save(fig, "sharing")


def scarcity():
    P = predictions()["dims_vs_bits"]; g = collections.defaultdict(list)
    for r in load("dims_vs_bits"): g[(r["name"], r["tags"].get("d", r["tags"].get("snr_")))].append(r["final"]["retention"])
    ch = collections.defaultdict(list)
    for c in json.load(open(os.path.join(spec.RES, "channel_optimum.json"))): ch[c["snr"]].append(c["retention"])
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    W = [1, 2, 3, 4, 6, 8]
    T = np.array([[0, 0]] + [P["widths"][str(d)]["best_code"]["retention"] for d in W] + [[1, 1]])
    R = np.array([[0, 0]] + P["rd_retention"] + [[1, 1]])
    C = np.array([[0, 0]] + [np.mean(ch[k], 0) for k in sorted(ch)] + [[1, 1]])
    ax.plot(T[:, 1], T[:, 0], color=BLUE, lw=2, label="Theory: best d-number code", zorder=2)
    ax.plot(R[:, 1], R[:, 0], color=ORANGE, lw=2, label="Theory: rate–distortion", zorder=2)
    ax.plot(C[:, 1], C[:, 0], color=ORANGE, lw=1.3, dashes=(5, 3), label="Ideal one-position code for this noisy channel", zorder=2)
    lab = dict(fontsize=8, color=INK2)
    for d in W:
        Y = np.array(g[("dims", d)]); Y = Y[Y[:, 0] > .5] if d == 1 else Y; m = Y.mean(0)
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
    for ax in axs[1:]: ax.set_xticks([1, 1.2, 2, 3]); ax.set_xticklabels(["1×", "1.2×", "2×", "3×"]); ax.set_xlim(.93, 3.3)
    axs[0].set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); axs[0].set_ylabel("Models that keep the slow belief"); fig.supxlabel("Value of the slow belief relative to the fast one", fontsize=9, color=INK2, y=-.045)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.1), ncol=2, fontsize=8.5, labelcolor=INK2)
    save(fig, "contest")


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in ("staircase", "currency", "scarcity", "sharing", "contest", "slack", "register") if n in globals()]
    for n in names: globals()[n]()

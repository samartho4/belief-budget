"""Figures for the Pythia test, drawn from results/pythia/outcomes.json only.  usage: python pythia/figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, RES, TEST_MODELS, WIDTH  # noqa: E402

BLUE, INK, INK2, GRID, AXIS, GRAY = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # sequential blue, steps 250/400/550/700: model size
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "savefig.dpi": 220,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})
NAMES = {"learned_first": "Learned first by the larger model", "hedging": "Hedging (higher temperature)",
         "equal_shares": "Equal shares of every gain", "best_code": "Best k-number code",
         "water_filling": "Rate–distortion (water-filling)", "largest_first": "Largest gains first",
         "frequent_first": "Frequent patterns first"}


def label(name):
    return f"{name.split('-')[1]} (width {WIDTH[name]})"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


def rules(O):
    have = [n for n in TEST_MODELS if n in O["models"]]
    M = O["models"]
    order = sorted(NAMES, key=lambda k: np.mean([M[n]["scores"].get(k, 0) for n in have]))
    y = np.arange(len(order))
    lo_x = -0.3
    fig, axs = plt.subplots(1, len(have), figsize=(2.15 * len(have) + 1.7, 3.1), sharey=True, gridspec_kw=dict(wspace=.16))
    for ax, n in zip(np.atleast_1d(axs), have):
        sc, ci = M[n]["scores"], M[n]["ci"]
        for yi, k in zip(y, order):
            v = sc.get(k, np.nan)
            if not np.isfinite(v):
                ax.text(.03, yi, "no match", va="center", fontsize=7.8, color=INK2)
                continue
            ax.barh(yi, max(v, lo_x), height=.58, color=BLUE if k == "learned_first" else GRAY, zorder=2)
            lo, hi = ci[k]
            ax.plot([max(lo, lo_x), max(hi, lo_x)], [yi, yi], color=INK, lw=1.0, zorder=3, solid_capstyle="butt")
            txt = f"{v:.2f}".replace("-", "\u2212")
            if v > 0.5:
                ax.text(min(v, 1) - .03, yi, txt, va="center", ha="right", fontsize=7.8, color="white", zorder=4)
            else:
                ax.text(max(hi, 0) + .03, yi, txt, va="center", fontsize=7.8, color=INK)
        if "ceiling" in sc:
            ax.axvline(sc["ceiling"], color=INK2, lw=1.1, dashes=(4, 3), zorder=1)
        ax.axvline(0, color=AXIS, lw=.8, zorder=1)
        ax.set_title(label(n), loc="left", fontsize=9, fontweight="semibold", color=INK, pad=6)
        ax.set_xlim(lo_x, 1.05)
        ax.set_xticks([0, .5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    np.atleast_1d(axs)[0].set_yticks(y)
    np.atleast_1d(axs)[0].set_yticklabels([NAMES[k] for k in order], color=INK, fontsize=8.6)
    fig.supxlabel("Share of the per-token error removed (1 = perfect; bars stop at \u22120.3; lines: 95% intervals; "
                  "dashed: another training run of the small model)", fontsize=8.4, color=INK2, y=-.04)
    save(fig, "pythia_rules")


def curve(O):
    have = [n for n in TEST_MODELS if n in O["models"]]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ends = []
    for c, n in zip(RAMP, have):
        rows = np.array(O["models"][n]["curve"], float)
        ax.plot(rows[:, 0], rows[:, 2], color=c, lw=2, marker="o", ms=4.2, mec="white", mew=.8, zorder=3, label=label(n))
        if rows.shape[1] > 3:
            ax.plot(rows[:, 0], rows[:, 3], color=c, lw=1.3, dashes=(3, 2.5), zorder=2)
        ends.append([rows[-1, 0], rows[-1, 2], n, c])
        ax.plot([O["models"][n]["matched_step"]], [-0.065], marker="v", ms=6.5, color=c, mec="white", mew=.6,
                clip_on=False, zorder=4)
    # direct labels at the line ends, nudged apart
    ends.sort(key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + .075)
    for (x, _, n, c), yy in zip(ends, ys):
        ax.annotate(n.split("-")[1], (x, yy), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.2,
                    color=INK2, fontweight="semibold")
    ax.set_xscale("log")
    ax.axhline(0, color=AXIS, lw=.8, zorder=1)
    ax.set_ylim(-.1, 1.1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Step at which Pythia-410m first had half of its final gain on the token (log scale)")
    ax.set_ylabel("Share of the gain the small model keeps")
    ax.legend(loc="lower left", fontsize=8, labelcolor=INK2, handlelength=1.6, title="Small model (dashed: 410m at the step of equal loss)",
              title_fontsize=7.8)
    ax.get_legend().get_title().set_color(INK2)
    save(fig, "pythia_curve")


if __name__ == "__main__":
    O = json.loads((RES / "outcomes.json").read_text())
    rules(O)
    curve(O)

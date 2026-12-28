"""Can small models forecast, token by token, what a larger model will get right? (PREREG.md, Addendum R)

    python pythia/forecast.py

Uses only the 14m-160m runs (original and seed 1, every scored step) and one number about the target: its mean
loss. For each token, fits its loss against the model's mean loss over the small-model states with mean loss at
most 3.0, as a straight line, and reads the line at the target's mean loss; the forecast is then shifted to have
that mean. Baseline: the 160m's best state (step 100,000; the two runs averaged) shifted to the same mean.
Targets: Pythia-410m at the end of training, original run and seed 1. Tokens with gains above 1 nat in both 410m
runs, document 37 left out, losses capped at 20 nats.

Outputs: results/pythia/outcomes_r.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import RES, scored_steps  # noqa: E402

SMALL = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]
CAP, LMAX = 20.0, 3.0
TARGETS = ["pythia-410m", "pythia-410m-seed1"]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    D, _ = P3.setup()
    m = D["m"] & (D["doc"] != 37)
    # small-model states (mean loss over all tokens, as a scaling law would give it)
    Ls, Ys = [], []
    for n in SMALL:
        for run in [n, n + "-seed1"]:
            for s in scored_steps(run, "test"):
                y = np.minimum(load_loss(run, s), CAP)
                L = float(load_loss(run, s).mean())
                if L <= LMAX:
                    Ls.append(L)
                    Ys.append(y[m])
    Ls, Ys = np.array(Ls), np.stack(Ys)
    X = np.column_stack([np.ones_like(Ls), Ls - Ls.mean()])
    coef, *_ = np.linalg.lstsq(X, Ys, rcond=None)           # (2, tokens): intercept and slope per token
    base = np.mean([np.minimum(load_loss(r, 100000), CAP)[m] for r in ["pythia-160m", "pythia-160m-seed1"]], 0)
    out = {"n_states": int(len(Ls)), "state_mean_losses": sorted(round(float(x), 3) for x in Ls), "targets": {}}
    for t in TARGETS:
        y = np.minimum(load_loss(t, 143000), CAP)[m]
        Lt = float(load_loss(t, 143000).mean())
        f = coef[0] + coef[1] * (Lt - Ls.mean())
        f = f + (y.mean() - f.mean())                   # calibrated to the target's mean on these tokens
        b = base + (y.mean() - base.mean())
        sse_f, sse_b = float(((f - y) ** 2).sum()), float(((b - y) ** 2).sum())
        other = [u for u in TARGETS if u != t][0]
        yo = np.minimum(load_loss(other, 143000), CAP)[m]
        yo = yo + (y.mean() - yo.mean())
        ceiling = 1 - float(((yo - y) ** 2).sum()) / sse_b    # what the other 410m run itself achieves
        big = (b - y) > 1.0                                  # tokens the 410m gets at least 1 nat better
        auc_f = auc(-(f - b), big)
        out["targets"][t] = {"target_mean_loss": Lt, "skill": 1 - sse_f / sse_b, "other_410m_run_skill": ceiling,
                             "improvement_corr": corr(b - f, b - y), "auc_big_gains": auc_f,
                             "share_big_gains": float(big.mean())}
    s = out["targets"]
    out["checks"] = {"R1": s["pythia-410m"]["skill"] >= 0.10, "R2": s["pythia-410m-seed1"]["skill"] >= 0.10,
                     "R3": s["pythia-410m"]["improvement_corr"] >= 0.3}
    (RES / "outcomes_r.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "state_mean_losses"}, indent=1))


def auc(score, label):
    """Probability that a random positive outranks a random negative."""
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    npos = label.sum()
    nneg = len(label) - npos
    return float((ranks[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


if __name__ == "__main__":
    main()

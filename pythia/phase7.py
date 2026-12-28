"""Runs with the same start and the same data order (PREREG.md, Addendum N).

    python pythia/phase7.py

Per-token changes between two steps, and disagreements, for the original 160m run, the weight-seed runs (same
start; the model cards say the same data order) and seed 1 (other start, other order). Tokens with gains above
1 nat in both 410m runs, document 37 left out.

Outputs: results/pythia/outcomes_n.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import RES, scored_steps  # noqa: E402

O, W1, W2, S1 = "pythia-160m", "pythia-160m-weight-seed1", "pythia-160m-weight-seed2", "pythia-160m-seed1"
RUNS = [O, W1, W2, S1]
WINDOWS = [(64000, 100000), (100000, 143000)]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    D, _ = P3.setup()
    m = D["m"] & (D["doc"] != 37)
    y = {(r, s): load_loss(r, s)[m] for r in RUNS for s in [64000, 100000, 143000] if s in scored_steps(r, "test")}
    out = {"change_corr": {}, "disagreement": {}, "mean_loss": {f"{r}@{s}": float(v.mean()) for (r, s), v in y.items()}}
    for a, b in WINDOWS:
        ch = {r: y[(r, b)] - y[(r, a)] for r in RUNS if (r, a) in y and (r, b) in y}
        out["change_corr"][f"{a}-{b}"] = {f"{p}|{q}": corr(ch[p], ch[q]) for p, q in itertools.combinations(ch, 2)}
    for s in [64000, 100000, 143000]:
        have = [r for r in RUNS if (r, s) in y]
        out["disagreement"][str(s)] = {f"{p}|{q}": float(np.var(y[(p, s)] - y[(q, s)]) / 2)
                                       for p, q in itertools.combinations(have, 2)}
    cc, dd = out["change_corr"], out["disagreement"]
    late, mid = cc.get("100000-143000", {}), cc.get("64000-100000", {})
    k = lambda p, q: f"{p}|{q}" if f"{p}|{q}" in late or f"{p}|{q}" in mid else f"{q}|{p}"  # noqa: E731
    chk = {}
    if k(O, W2) in late and k(W2, S1) in late:
        chk["N1_late"] = late[k(O, W2)] >= 0.3 and late[k(O, W2)] - late[k(W2, S1)] >= 0.15
    if k(O, W2) in mid and k(W2, S1) in mid:
        chk["N1_mid"] = mid[k(O, W2)] - mid[k(W2, S1)] >= 0.08
    if "N1_late" in chk and "N1_mid" in chk:
        chk["N1"] = chk["N1_late"] and chk["N1_mid"]
    if k(W1, W2) in late:
        chk["N2"] = late[k(W1, W2)] >= 0.3
    d100 = dd.get("100000", {})
    get = lambda p, q: d100.get(f"{p}|{q}", d100.get(f"{q}|{p}"))  # noqa: E731
    if get(O, W2) is not None and get(W1, W2) is not None:
        ref = get(O, S1)
        chk["N3"] = get(O, W2) >= 0.75 * ref and get(W1, W2) >= 0.75 * ref
    # Addendum O: drift of the same-start, same-order pair against the same-start, other-order pair
    course = {}
    for st in [128, 512, 2000, 8000, 32000]:
        have = all(st in scored_steps(r, "test") for r in [O, W2, S1, "pythia-160m-data-seed1"])
        if not have:
            continue
        a, b, c, d = (load_loss(r, st)[D["m"]] for r in [O, W2, S1, "pythia-160m-data-seed1"])
        base = np.var(a - c)
        course[str(st)] = {"same_order": float(np.var(a - b) / base), "other_order": float(np.var(a - d) / base)}
    out["drift"] = course
    if course:
        chk["O1"] = all(v["same_order"] < v["other_order"] for v in course.values())
        if "128" in course:
            chk["O2"] = course["128"]["same_order"] < 0.05
        if "8000" in course:
            chk["O3"] = course["8000"]["same_order"] >= 0.6
    out["checks"] = chk
    (RES / "outcomes_n.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

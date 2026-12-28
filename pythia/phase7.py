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


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ---- Added after the review of 29 Dec (DECISIONS.md, D58): three kinds of pairs, losses capped at 20 nats ----
START = {"pythia-160m": "o", "pythia-160m-data-seed1": "o", "pythia-160m-data-seed2": "o",
         "pythia-160m-weight-seed1": "o", "pythia-160m-weight-seed2": "o",
         "pythia-160m-seed1": "s1", "pythia-160m-seed2": "s2"}
ORDER = {"pythia-160m": "o", "pythia-160m-weight-seed1": "o", "pythia-160m-weight-seed2": "o",
         "pythia-160m-data-seed1": "d1", "pythia-160m-data-seed2": "d2",
         "pythia-160m-seed1": "s1", "pythia-160m-seed2": "s2"}
CAP = 20.0


def kind_of(a, b):
    if START[a] != START[b]:
        return "other start"
    return "same start and order" if ORDER[a] == ORDER[b] else "same start, other order"


def levels(n_boot=300):
    D, _ = P3.setup()
    m = D["m"] & (D["doc"] != 37)
    doc = D["doc"][m]
    ndoc = int(D["doc"].max()) + 1
    rng = np.random.default_rng(2)
    draws = [rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)[doc] for _ in range(n_boot)]
    out = {}
    for st in [64000, 100000, 143000]:
        runs = [r for r in START if st in scored_steps(r, "test")]
        y = {r: np.minimum(load_loss(r, st)[m], CAP) for r in runs}
        pairs = list(itertools.combinations(runs, 2))

        def stat(w):
            w = w / w.sum()
            d = {}
            for a, b in pairs:
                x = y[a] - y[b]
                mu = (w * x).sum()
                d[(a, b)] = (w * (x - mu) ** 2).sum() / 2
            cat = {}
            for p, v in d.items():
                cat.setdefault(kind_of(*p), []).append(v)
            res = {k: float(np.mean(v)) for k, v in cat.items()}
            base = res.get("other start")
            return res, {k: v / base for k, v in res.items() if base and k != "other start"}, d

        est, ratio, d = stat(np.ones(m.sum()))
        boots = [stat(w)[1] for w in draws]
        ci = {k: [float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5))]
              for k in ratio}
        # run-level spread: leave each run out in turn
        loo = {}
        for r in runs:
            keep = {p: v for p, v in d.items() if r not in p}
            cat = {}
            for p, v in keep.items():
                cat.setdefault(kind_of(*p), []).append(v)
            if "other start" in cat:
                for k, v in cat.items():
                    if k != "other start":
                        loo.setdefault(k, []).append(float(np.mean(v) / np.mean(cat["other start"])))
        out[str(st)] = {"runs": runs, "mean": est, "ratio": ratio, "ci": ci,
                        "leave_one_run_out": {k: [min(v), max(v)] for k, v in loo.items()},
                        "n_pairs": {k: sum(1 for p in pairs if kind_of(*p) == k) for k in est}}
    (RES / "outcomes_n_levels.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "levels":
    levels()


# ---- Addendum T: second course pairs ----
def course2():
    D, _ = P3.setup()
    m = D["m"]
    W1_, DS2, S2 = "pythia-160m-weight-seed1", "pythia-160m-data-seed2", "pythia-160m-seed2"
    first = {"same": {2000: 0.520, 8000: 0.707, 32000: 0.792}, "other": {2000: 0.758, 8000: 0.892, 32000: 0.942}}
    out = {}
    for st in [2000, 8000, 32000]:
        if not all(st in scored_steps(r, "test") for r in [O, W1_, DS2, S2]):
            continue
        a, w1, d2, s2 = (load_loss(r, st)[m] for r in [O, W1_, DS2, S2])
        base = np.var(a - s2)
        out[str(st)] = {"same_order": float(np.var(a - w1) / base), "other_order": float(np.var(a - d2) / base)}
    chk = {}
    if len(out) == 3:
        chk["T1"] = all(abs(out[str(s)]["same_order"] - first["same"][s]) <= 0.1 for s in first["same"])
        chk["T2"] = all(abs(out[str(s)]["other_order"] - first["other"][s]) <= 0.1 for s in first["other"])
        chk["T3"] = all(v["same_order"] < v["other_order"] for v in out.values())
    res = {"course2": out, "checks": chk}
    (RES / "outcomes_t.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "course2":
    course2()

"""Score the rules of Addendum F against Pythia's small models and write results/pythia/outcomes.json.

    python pythia/analyse.py [--boot 1000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules as R  # noqa: E402
from common import (FINAL, OWN_GRID, REF, RES, TEST_MODELS, VOCAB, WIDTH, loss_path, runs,  # noqa: E402
                    scored_steps)

ALL = ["learned_first"] + R.RIVALS


def load_loss(name, step, split="test"):
    return np.load(loss_path(name, split, step)).reshape(-1).astype(np.float64)


def copyable(tokens):
    """True where the (previous token, token) pair already occurred earlier in the same sequence."""
    S, L = tokens.shape
    out = np.zeros((S, L - 1), bool)
    for s in range(S):
        seen = set()
        t = tokens[s]
        for j in range(1, L):
            pair = (int(t[j - 1]), int(t[j]))
            if pair in seen and t[j - 1] != 0:
                out[s, j - 1] = True
            seen.add(pair)
    return out.reshape(-1)


def build():
    T = np.load(RES / "text.npz")
    toks = T["test_tokens"].astype(np.int64)
    S, L = toks.shape
    tgt, prev = toks[:, 1:].reshape(-1), toks[:, :-1].reshape(-1)
    C = np.load(RES / "counts.npz")
    uni = C["unigram"].astype(np.float64)
    u = -np.log((uni[tgt] + 0.5) / (uni.sum() + 0.5 * VOCAB))
    key = prev * VOCAB + tgt
    bk, bc = C["bigram_keys"], C["bigram_counts"]
    idx = np.clip(np.searchsorted(bk, key), 0, len(bk) - 1)
    bigram = np.where(bk[idx] == key, bc[idx], 0)
    steps = scored_steps(REF, "test")
    assert steps[-1] == FINAL, steps
    traj = np.stack([load_loss(REF, s) for s in steps])
    G = np.load(RES / "grids.npz")
    D = dict(u=u, ref_final=traj[-1], g=u - traj[-1], traj=traj, steps=np.array(steps), bigram=bigram,
             temp_grid=G["temp"].astype(np.float64), code_grid=G["code"].astype(np.float64), k=G["k"],
             tau=G["tau"], seq=np.repeat(np.arange(S), L - 1), domain=T["test_domain"][:, 1:].reshape(-1),
             doc=np.unique(T["test_doc"][:, 1:].reshape(-1), return_inverse=True)[1],
             copyable=copyable(toks))
    ind = runs().get("indep", {})
    if REF in ind and scored_steps(ind[REF], "test"):
        s2 = scored_steps(ind[REF], "test")
        D["traj2"] = np.stack([load_loss(ind[REF], s) for s in s2])
        D["steps2"] = np.array(s2)
        D["ref2_final"] = load_loss(ind[REF], FINAL) if FINAL in s2 else None
    return D


def t50(D):
    """Index of the first reference checkpoint with at least half of the final gain over the unigram."""
    thr = D["u"] - 0.5 * D["g"]
    reached = D["traj"] <= thr[None]
    first = np.argmax(reached, 0)
    first[~reached.any(0)] = len(D["steps"]) - 1
    return first


def retention(D, y, ref_gain_final, mask):
    return float((D["u"][mask] - y[mask]).sum() / (D["u"][mask] - ref_gain_final[mask]).sum())


def gain_band_tests(D, y, idx50, rng):
    """F2, F5, F6: retention by learning time and by copyability, within deciles of the independent gain."""
    ref2 = D.get("ref2_final")
    if ref2 is None:
        ref2 = D["ref_final"]
    g2 = D["u"] - ref2
    m = (D["g"] > 1) & (g2 > 1)
    ii = np.flatnonzero(m)
    dec = np.digitize(g2[ii], np.quantile(g2[ii], np.linspace(0, 1, 11)[1:-1]))
    tie = rng.random(len(ii))
    early_late, copy_rows = [], []
    for k in range(10):
        sel = ii[dec == k]
        order = sel[np.lexsort((tie[dec == k], idx50[sel]))]
        n3 = len(order) // 3
        e, l_ = order[:n3], order[-n3:]
        mk_e = np.zeros(len(y), bool); mk_e[e] = True
        mk_l = np.zeros(len(y), bool); mk_l[l_] = True
        early_late.append((retention(D, y, ref2, mk_e), retention(D, y, ref2, mk_l)))
        cp = np.zeros(len(y), bool); cp[sel[D["copyable"][sel]]] = True
        nc = np.zeros(len(y), bool); nc[sel[~D["copyable"][sel]]] = True
        copy_rows.append((int(cp.sum()), retention(D, y, ref2, cp) if cp.sum() else float("nan"),
                          retention(D, y, ref2, nc)))
    order = ii[np.lexsort((tie, idx50[ii]))]
    n3 = len(order) // 3
    third = []
    for part in (order[:n3], order[n3:-n3], order[-n3:]):
        mk = np.zeros(len(y), bool); mk[part] = True
        third.append(retention(D, y, ref2, mk))
    f2 = sum(e > l_ for e, l_ in early_late)
    f5 = sum(n >= 30 and c > nc for n, c, nc in copy_rows)
    return dict(n_tokens=int(m.sum()), early_late=early_late, f2_deciles=f2, copy=copy_rows, f5_deciles=f5,
                thirds=third)


def freq_controlled(D, y, idx50, rng):
    """Exploratory: F2 within gain deciles AND bigram-frequency terciles (does learning order add to frequency?)."""
    ref2 = D.get("ref2_final")
    if ref2 is None:
        ref2 = D["ref_final"]
    g2 = D["u"] - ref2
    m = (D["g"] > 1) & (g2 > 1)
    ii = np.flatnonzero(m)
    dec = np.digitize(g2[ii], np.quantile(g2[ii], np.linspace(0, 1, 11)[1:-1]))
    cells, wins = 0, 0
    for k in range(10):
        sel = ii[dec == k]
        f = D["bigram"][sel].astype(float) + rng.random(len(sel)) * 1e-3
        ter = np.digitize(f, np.quantile(f, [1 / 3, 2 / 3]))
        for t in range(3):
            c = sel[ter == t]
            if len(c) < 90:
                continue
            o = c[np.lexsort((rng.random(len(c)), idx50[c]))]
            n3 = len(o) // 3
            me, ml = np.zeros(len(y), bool), np.zeros(len(y), bool)
            me[o[:n3]] = True
            ml[o[-n3:]] = True
            cells += 1
            wins += retention(D, y, ref2, me) > retention(D, y, ref2, ml)
    return dict(cells=cells, early_wins=wins)


def matched(grid_means, values, target, increasing):
    for a in range(len(values) - 1):
        lo, hi = sorted((grid_means[a], grid_means[a + 1]))
        if lo <= target <= hi and grid_means[a] != grid_means[a + 1]:
            lam = (target - grid_means[a]) / (grid_means[a + 1] - grid_means[a])
            return float(np.exp((1 - lam) * np.log(values[a]) + lam * np.log(values[a + 1])))
    return None


def evaluate(y, D, w, extra=None):
    P = R.all_rules(y, D, w)
    base = P["null"]
    sc = {k: R.score(y, P[k], base, w) for k in ALL if P[k] is not None}
    sa = {k: R.score_abs(y, P[k], base, w) for k in ALL if P[k] is not None}
    t = R.wmean(y, w)
    if extra is not None:
        if "indep_small" in extra:
            sc["ceiling"] = R.score(y, R.shifted(extra["indep_small"], t, w), base, w)
            sa["ceiling"] = R.score_abs(y, R.shifted(extra["indep_small"], t, w), base, w)
        if "traj2" in D:
            p2 = R.learned_first(D["traj2"], t, w)[0]
            if p2 is not None:
                sc["learned_first_indep"] = R.score(y, p2, base, w)
    return sc, sa


def best_param(y, D, w, span=1.0, n=41):
    """Robustness: each rule's parameter chosen for least squared error instead of by the mean."""
    t0 = R.wmean(y, w)
    base = R.null(D["ref_final"], t0, w)
    best = {k: -np.inf for k in ALL}
    for t in np.linspace(t0 - span, t0 + span, n):
        P = R.all_rules(np.full_like(y, t), D, w)
        for k in ALL:
            if P[k] is not None:
                best[k] = max(best[k], R.score(y, P[k], base, w))
    return best


def main(n_boot):
    D = build()
    ind = runs().get("indep", {})
    idx50 = t50(D)
    rng = np.random.default_rng(0)
    S = int(D["seq"].max()) + 1
    out = {"steps": D["steps"].tolist(), "ref_mean": {int(s): float(m) for s, m in zip(D["steps"], D["traj"].mean(1))},
           "indep_runs": ind, "models": {}}
    code_means, temp_means = D["code_grid"].mean(1), D["temp_grid"].mean(1)
    for name in TEST_MODELS:
        if not loss_path(name, "test", FINAL).exists():
            continue
        y = load_loss(name, FINAL)
        extra = {}
        if name in ind and loss_path(ind[name], "test", FINAL).exists():
            extra["indep_small"] = load_loss(ind[name], FINAL)
        w1 = np.ones_like(y)
        sc, sa = evaluate(y, D, w1, extra)
        lf, (a, b, lam) = R.learned_first(D["traj"], y.mean(), w1)
        step_star = float(np.exp((1 - lam) * np.log(D["steps"][a]) + lam * np.log(D["steps"][b])))
        boots = {k: [] for k in sc}
        for _ in range(n_boot):
            cnt = rng.multinomial(S, np.full(S, 1 / S)).astype(np.float64)
            wb = cnt[D["seq"]]
            s_b, _ = evaluate(y, D, wb, extra)
            for k in boots:
                boots[k].append(s_b.get(k, np.nan))
        B = {k: np.array(v) for k, v in boots.items()}
        # Not frozen: documents rather than sequences resampled (long documents span many sequences).
        ndoc = int(D["doc"].max()) + 1
        boots_doc = {k: [] for k in ["learned_first"] + R.RIVALS}
        for _ in range(max(n_boot // 2, 1)):
            cnt = rng.multinomial(ndoc, np.full(ndoc, 1 / ndoc)).astype(np.float64)
            s_b, _ = evaluate(y, D, cnt[D["doc"]])
            for k in boots_doc:
                boots_doc[k].append(s_b.get(k, np.nan))
        Bd = {k: np.array(v) for k, v in boots_doc.items()}
        ratio_doc = Bd["learned_first"] / np.max(np.stack([Bd[k] for k in R.RIVALS]), 0)
        rivals = {k: sc[k] for k in R.RIVALS if k in sc}
        best_rival = max(rivals, key=rivals.get)
        diff = B["learned_first"] - np.max(np.stack([B[k] for k in rivals]), 0)
        ratio = B["learned_first"] / np.max(np.stack([B[k] for k in rivals]), 0)
        bands = gain_band_tests(D, y, idx50, np.random.default_rng(1))
        k_match = matched(code_means, D["k"].astype(float), y.mean(), increasing=False)
        width = WIDTH[name]
        kpos = list(D["k"]).index(width) if width in list(D["k"]) else None
        out["models"][name] = dict(
            mean_loss=float(y.mean()), matched_step=step_star, scores=sc, scores_abs=sa,
            ci={k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in B.items()},
            best_rival=best_rival, ratio=float(sc["learned_first"] / rivals[best_rival]),
            ratio_ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
            diff_ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            ci_doc={k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in Bd.items()},
            ratio_ci_doc=[float(np.nanpercentile(ratio_doc, 2.5)), float(np.nanpercentile(ratio_doc, 97.5))],
            best_param=best_param(y, D, w1),
            matched_k=k_match, code_loss_at_width=(float(code_means[kpos]) if kpos is not None else None),
            matched_tau=matched(temp_means, D["tau"], y.mean(), increasing=True),
            bands=bands,
            domains=domain_retention(D, y), curve=retention_curve(D, y, idx50, pred=lf),
            review=review_checks(D, y, idx50, lf, sc.get("ceiling")),
            freq_controlled=freq_controlled(D, y, idx50, np.random.default_rng(2)),
            neighbours={m2: R.score(y, R.shifted(load_loss(m2, FINAL), y.mean(), w1), R.null(D["ref_final"], y.mean(), w1), w1)
                        for m2 in TEST_MODELS if m2 != name and loss_path(m2, "test", FINAL).exists()},
        )
        print(name, json.dumps({k: round(v, 3) for k, v in sc.items()}), "ratio", round(out["models"][name]["ratio"], 2),
              "F2", bands["f2_deciles"], "F5", bands["f5_deciles"], "thirds", np.round(bands["thirds"], 3), flush=True)
    out["own"] = own_trajectories(D, idx50)
    out["other_model_at_matched_loss"] = other_model_at_matched_loss(D)
    out["checks"] = checks(out)
    (RES / "outcomes.json").write_text(json.dumps(out, indent=1))


def retention_curve(D, y, idx50, min_tokens=300, pred=None):
    """Share of gain kept, by the reference checkpoint at which each token reached half of its final gain.
    With `pred`, a fourth column gives the same share for the learned-first prediction (added after review)."""
    ref2 = D.get("ref2_final")
    if ref2 is None:
        ref2 = D["ref_final"]
    m = (D["g"] > 1) & ((D["u"] - ref2) > 1)
    rows = []
    for k, step in enumerate(D["steps"]):
        mk = m & (idx50 == k)
        if mk.sum() >= min_tokens:
            row = [int(step), int(mk.sum()), retention(D, y, ref2, mk)]
            if pred is not None:
                row.append(retention(D, pred, ref2, mk))
            rows.append(row)
    return rows


def review_checks(D, y, idx50, lf, ceiling):
    """Added after the adversarial review (not planned in advance)."""
    w = np.ones_like(y)
    base = R.null(D["ref_final"], y.mean(), w)
    means = D["traj"].mean(1)
    k = int(np.argmin(np.abs(means - y.mean())))
    out = {"single_checkpoint": {"step": int(D["steps"][k]),
                                 "score": R.score(y, R.shifted(D["traj"][k], y.mean(), w), base, w)}}
    if ceiling is not None:
        out["noise_ceiling"] = (1 + ceiling) / 2   # seed noise independent, equal variance in both runs
    ref2 = D.get("ref2_final")
    if ref2 is None:
        ref2 = D["ref_final"]
    m = (D["g"] > 1) & ((D["u"] - ref2) > 1)
    ii = np.flatnonzero(m)
    o = ii[np.lexsort((np.random.default_rng(1).random(len(ii)), idx50[ii]))]
    n3 = len(o) // 3
    late = np.zeros(len(y), bool)
    late[o[-n3:]] = True
    out["latest_third"] = {"small": retention(D, y, ref2, late), "learned_first_pred": retention(D, lf, ref2, late),
                           "share_half_learned_by_1000": float((D["steps"][idx50[o[-n3:]]] <= 1000).mean())}
    # finer frequency control: deciles of word-pair count within each gain decile
    g2 = D["u"] - ref2
    dec = np.digitize(g2[ii], np.quantile(g2[ii], np.linspace(0, 1, 11)[1:-1]))
    rng = np.random.default_rng(3)
    cells = wins = 0
    for kk in range(10):
        sel = ii[dec == kk]
        f = D["bigram"][sel].astype(float) + rng.random(len(sel)) * 1e-3
        fd = np.digitize(f, np.quantile(f, np.linspace(0, 1, 11)[1:-1]))
        for t in range(10):
            c = sel[fd == t]
            if len(c) < 90:
                continue
            oc = c[np.lexsort((rng.random(len(c)), idx50[c]))]
            n3c = len(oc) // 3
            me, ml = np.zeros(len(y), bool), np.zeros(len(y), bool)
            me[oc[:n3c]] = True
            ml[oc[-n3c:]] = True
            cells += 1
            wins += retention(D, y, ref2, me) > retention(D, y, ref2, ml)
    out["freq_controlled_10x10"] = {"cells": cells, "early_wins": wins}
    # copying for word pairs never seen in the counts
    unseen = m & (D["bigram"] == 0)
    cp, nc = unseen & D["copyable"], unseen & ~D["copyable"]
    out["copy_unseen_pairs"] = {"n_copy": int(cp.sum()), "copy": retention(D, y, ref2, cp) if cp.sum() else None,
                                "n_other": int(nc.sum()), "other": retention(D, y, ref2, nc) if nc.sum() else None}
    return out


def domain_retention(D, y):
    meta = json.loads((RES / "text_meta.json").read_text())
    ref2 = D.get("ref2_final")
    if ref2 is None:
        ref2 = D["ref_final"]
    m = (D["u"] - ref2) > 1
    res = {}
    for k, nm in enumerate(meta["domains"]):
        mk = m & (D["domain"] == k)
        if mk.sum() >= 2000:
            res[nm] = [int(mk.sum()), retention(D, y, ref2, mk)]
    return res


def own_trajectories(D, idx50):
    """Exploratory: along each small model's own training, how well does the matched reference predict it,
    and how do late changes depend on when the reference learned each token?"""
    res = {}
    terc = np.digitize(idx50, np.quantile(idx50, [1 / 3, 2 / 3]))
    m = D["g"] > 1
    for name in TEST_MODELS:
        steps = [s for s in OWN_GRID if loss_path(name, "test", s).exists()]
        if len(steps) < 3:
            continue
        row = {}
        for s in steps:
            y = load_loss(name, s)
            w = np.ones_like(y)
            lf = R.learned_first(D["traj"], y.mean(), w)[0]
            eq = R.equal_shares(D["u"], D["g"], y.mean(), w)[0]
            base = R.null(D["ref_final"], y.mean(), w)
            row[s] = dict(mean=float(y.mean()),
                          learned_first=(R.score(y, lf, base, w) if lf is not None else None),
                          equal_shares=R.score(y, eq, base, w),
                          by_tercile=[float(y[m & (terc == k)].mean()) for k in range(3)])
        res[name] = row
    return res


def other_model_at_matched_loss(D):
    """Added after review: a smaller Pythia model's own checkpoint at the target's mean loss, as the predictor."""
    res = {}
    for name in TEST_MODELS:
        y = load_loss(name, FINAL)
        w = np.ones_like(y)
        base = R.null(D["ref_final"], y.mean(), w)
        for other in TEST_MODELS:
            if other == name:
                continue
            steps = [s for s in scored_steps(other, "test") if s < FINAL]
            if len(steps) < 2:
                continue
            traj = np.stack([load_loss(other, s) for s in steps])
            pred = R.learned_first(traj, y.mean(), w)[0]
            if pred is not None:
                res[f"{other} -> {name}"] = R.score(y, pred, base, w)
    return res


def checks(out):
    """Pass/fail for the frozen predictions F1-F6 (wording in PREREG.md)."""
    M = out["models"]
    c = {}
    have = [n for n in TEST_MODELS if n in M]
    c["F1_highest_all"] = all(M[n]["scores"]["learned_first"] > max(M[n]["scores"][k] for k in R.RIVALS) for n in have)
    c["F1_ratio_1.5"] = {n: M[n]["ratio"] for n in have if n != "pythia-160m"}
    c["F1"] = c["F1_highest_all"] and all(v >= 1.5 for v in c["F1_ratio_1.5"].values())
    c["F2"] = {n: M[n]["bands"]["f2_deciles"] for n in have}
    c["F2_pass"] = all(v >= 9 for v in c["F2"].values())
    if all("learned_first_indep" in M[n]["scores"] for n in have):
        c["F3"] = {n: M[n]["scores"]["learned_first_indep"] - M[n]["scores"]["learned_first"] for n in have}
        c["F3_pass"] = all(abs(v) <= 0.05 for v in c["F3"].values())
    c["F4"] = {n: M[n]["mean_loss"] - M[n]["code_loss_at_width"] for n in have
               if n != "pythia-160m" and M[n]["code_loss_at_width"] is not None}
    c["F4_pass"] = all(v >= 0.2 for v in c["F4"].values())
    c["F5"] = {n: M[n]["bands"]["f5_deciles"] for n in have}
    c["F5_pass"] = all(v >= 8 for v in c["F5"].values())
    if "pythia-14m" in M:
        th = M["pythia-14m"]["bands"]["thirds"]
        c["F6"] = th
        c["F6_pass"] = th[2] < 0.3 and th[0] > 0.7
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    main(ap.parse_args().boot)

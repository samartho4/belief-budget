"""Rules that predict a small model's per-token losses from a larger reference model (Addendum F).

Every rule has one parameter, set so that the (weighted) mean of its prediction equals the small model's
mean loss. Weights `w` are sequence multiplicities in a bootstrap resample (ones for the plain estimate).
"""
import numpy as np


def wmean(x, w):
    return float(np.dot(x, w) / w.sum())


def interp_grid(grid, target, w, increasing):
    """grid: (K, N) predictions ordered by the rule's parameter. Returns the prediction whose weighted mean
    equals `target`, interpolating between the first neighbouring pair that brackets it, and (a, b, lam)."""
    m = grid @ w / w.sum()
    for a in range(len(m) - 1):
        lo, hi = (m[a], m[a + 1]) if increasing else (m[a + 1], m[a])
        if lo <= target <= hi and m[a] != m[a + 1]:
            lam = (target - m[a]) / (m[a + 1] - m[a])
            return (1 - lam) * grid[a] + lam * grid[a + 1], (a, a + 1, float(lam))
    return None, None


def learned_first(traj, target, w):
    """traj: (K, N) reference losses at increasing training steps. First crossing of the target mean."""
    m = traj @ w / w.sum()
    for a in range(len(m) - 1):
        if m[a] > target >= m[a + 1]:
            lam = (m[a] - target) / (m[a] - m[a + 1])
            return (1 - lam) * traj[a] + lam * traj[a + 1], (a, a + 1, float(lam))
    return None, None


def equal_shares(u, g, target, w):
    rho = (wmean(u, w) - target) / wmean(g, w)
    return u - rho * g, rho


def null(ref, target, w):
    return ref + (target - wmean(ref, w))


def shifted(x, target, w):
    return x + (target - wmean(x, w))


def water_filling(ref, g, target, w):
    """Each token gives up min(gain, theta) (reverse water-filling over tokens)."""
    gp = np.maximum(g, 0.0)
    need = (target - wmean(ref, w)) * w.sum()
    if need <= 0:
        return ref.copy(), 0.0
    o = np.argsort(gp)
    gs, ws = gp[o], w[o]
    cwg = np.concatenate([[0.0], np.cumsum(ws * gs)])     # sum of w*g over tokens below index j
    cw = np.concatenate([[0.0], np.cumsum(ws)])
    W = cw[-1]
    # F(theta) = sum_{g<theta} w g + theta * sum_{g>=theta} w, evaluated at theta = gs[j]
    F = cwg[:-1] + gs * (W - cw[:-1])
    j = int(np.searchsorted(F, need))
    if j >= len(gs):
        return ref + gp, float(gs[-1])
    theta = (need - cwg[j]) / (W - cw[j])
    return ref + np.minimum(gp, theta), float(theta)


def drop_in_order(ref, g, key, target, w):
    """Tokens give up their whole gain in increasing order of `key`; tokens with equal keys give up the
    same fraction (the boundary group is shared out evenly)."""
    gp = np.maximum(g, 0.0)
    need = (target - wmean(ref, w)) * w.sum()
    if need <= 0:
        return ref.copy(), None
    o = np.argsort(key, kind="stable")
    ks = key[o]
    contrib = (w * gp)[o]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    gsum = np.add.reduceat(contrib, starts)
    cum = np.cumsum(gsum)
    gi = int(np.searchsorted(cum, need))
    frac = np.zeros(len(gp))
    ends = np.r_[starts[1:], len(ks)]
    if gi >= len(gsum):
        frac[:] = 1.0
        cut = ks[-1]
    else:
        before = cum[gi - 1] if gi > 0 else 0.0
        phi = (need - before) / gsum[gi] if gsum[gi] > 0 else 1.0
        frac_sorted = np.zeros(len(gp))
        frac_sorted[:starts[gi]] = 1.0
        frac_sorted[starts[gi]:ends[gi]] = phi
        frac[o] = frac_sorted
        cut = ks[starts[gi]]
    return ref + frac * gp, cut


def score(y, pred, base, w):
    """Share of the null's weighted squared error removed by `pred` (1 = perfect, 0 = no better than null)."""
    return 1.0 - float(np.dot(w, (y - pred) ** 2) / np.dot(w, (y - base) ** 2))


def score_abs(y, pred, base, w):
    return 1.0 - float(np.dot(w, np.abs(y - pred)) / np.dot(w, np.abs(y - base)))


def all_rules(y, D, w):
    """Predictions of every rule for target losses y. D holds the reference data (see analyse.py)."""
    t = wmean(y, w)
    ref = D["ref_final"]
    P = {"null": null(ref, t, w)}
    P["learned_first"] = learned_first(D["traj"], t, w)[0]
    P["equal_shares"] = equal_shares(D["u"], D["g"], t, w)[0]
    P["hedging"] = interp_grid(D["temp_grid"], t, w, increasing=True)[0]
    P["best_code"] = interp_grid(D["code_grid"], t, w, increasing=False)[0]
    P["water_filling"] = water_filling(ref, D["g"], t, w)[0]
    P["largest_first"] = drop_in_order(ref, D["g"], D["g"], t, w)[0]
    P["frequent_first"] = drop_in_order(ref, D["g"], D["bigram"].astype(float), t, w)[0]
    return P


RIVALS = ["equal_shares", "hedging", "best_code", "water_filling", "largest_first", "frequent_first"]

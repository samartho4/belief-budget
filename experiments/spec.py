"""Every process and training condition used in the study, defined once.

Nothing in this file depends on a trained transformer.  Processes are drawn from fixed seeds or
picked from theory; the parameter `u` is solved so that each belief has a prescribed value (nats of
next-token information per token).
"""
import functools, json, os
import numpy as np
from scipy.optimize import brentq
from beliefbudget.process import Factor, Process, factor_stats

T = 32
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


@functools.lru_cache(None)
def value_of(n, eps, u):
    return factor_stats(Factor(n, eps, u), T=T, B=8000, seed=11)["value"]


def solve_u(n, eps, v):
    """Emission noise giving value v at this n and eps; None if the value is out of reach."""
    if value_of(n, eps, 1e-4) <= v:
        return None
    return round(brentq(lambda u: value_of(n, eps, u) - v, 1e-4, (n - 1) / n - 1e-3, xtol=1e-4), 4)


def fac(n, eps, v, hard=False):
    u = solve_u(n, eps, v)
    assert u is not None, (n, eps, v)
    return Factor(n, eps, u, hard)


# ---- E1: eight binary beliefs, values falling by a constant factor, time scales in random order
def staircase():
    rng = np.random.default_rng(3)
    vals = 0.24 * 0.78 ** np.arange(8)
    hi = [min(0.2, 0.95 * _eps_max(2, v)) for v in vals]
    eps = [round(float(np.exp(rng.uniform(np.log(0.015), np.log(h)))), 4) for h in hi]
    return Process(tuple(fac(2, e, float(v)) for e, v in zip(eps, vals)))


def _eps_max(n, v):
    lo, hi = 1e-3, (n - 1) / n - 1e-3
    return brentq(lambda e: value_of(n, round(e, 5), 1e-4) - v, lo, hi, xtol=1e-3)


# ---- E2: random products of plain beliefs; value, size and time scale drawn independently
def random_processes(N=24, seed=2026, hard_p=0.0, ns=(2, 3, 4, 5), Ks=(3, 4), eps=(0.02, 0.2), val=(0.04, 0.25), Vmax=96):
    rng = np.random.default_rng(seed); out = []
    while len(out) < N:
        K = int(rng.choice(Ks)); n = rng.choice(ns, K); fs = []
        for nk in n:
            e = round(float(np.exp(rng.uniform(*np.log(eps)))), 4); v = float(np.exp(rng.uniform(*np.log(val))))
            u = solve_u(int(nk), e, v)
            if u is None: break
            fs.append(Factor(int(nk), e, u, bool(rng.random() < hard_p)))
        if len(fs) == K and np.prod(n) <= Vmax and (hard_p == 0 or 0 < sum(f.hard for f in fs) < K):
            out.append(Process(tuple(fs)))
    return out


def plain_set():
    return random_processes()


def mixed_set():
    return random_processes(N=16, seed=77, hard_p=0.5, ns=(2, 3), Ks=(3,), eps=(0.02, 0.06), val=(0.05, 0.12))


# ---- E3: one graded yes/no belief against one 12-way belief (picked from theory, see PREREG)
def dims_vs_bits():
    return Process((fac(2, 0.03, 0.048), Factor(12, 0.02, 0.6)))


# ---- E4: two equally valuable binary beliefs with increasingly different memory lengths
E4_EPS = [(0.10, 0.10), (0.085, 0.115), (0.07, 0.13), (0.06, 0.145), (0.05, 0.16), (0.04, 0.175), (0.03, 0.19), (0.02, 0.21), (0.01, 0.22)]


def share_pairs(v=0.15):
    return [Process((fac(2, a, v), fac(2, b, v))) for a, b in E4_EPS]


# ---- E4b (addendum): four equally valuable beliefs, two forget fast and two slowly, two dimensions
def grouping(kind="mixed", v=0.12):
    eps = dict(mixed=(0.015, 0.21, 0.025, 0.17), same=(0.07, 0.07, 0.07, 0.07))[kind]     # slow, fast, slow, fast
    return Process(tuple(fac(2, e, v) for e in eps))


# ---- E5: a slow belief (plain or hard) against a fast plain one worth 1/r as much
E5_R = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
SLOW = (2, 0.02, 0.25)


def contest(r, hard):
    v = value_of(*SLOW)
    return Process((fac(2, 0.1, v / r), Factor(*SLOW, hard)))


def two_easy_one_hard(hard=True):
    v = value_of(*SLOW)
    return Process((fac(2, 0.1, v / 2), fac(2, 0.06, v / 2.5), Factor(*SLOW, hard)))


def pdict(p):
    return [f.dict() for f in p.factors]


def pload(d):
    return Process(tuple(Factor(**f) for f in d))


if __name__ == "__main__":
    show = lambda p: " x ".join(f"({f.n},{f.eps},{f.u}{',hard' if f.hard else ''};{value_of(f.n, f.eps, f.u):.3f})" for f in p.factors)
    print("staircase", show(staircase()))
    for i, p in enumerate(plain_set()): print("plain", i, "V", p.V, "D", p.D, show(p))
    for i, p in enumerate(mixed_set()): print("mixed", i, "V", p.V, "D", p.D, show(p))
    print("dims_vs_bits", show(dims_vs_bits()))
    from beliefbudget.theory import filter_decay
    for p in share_pairs(): print("share", show(p), "memory", [round(-1 / np.log(max(filter_decay(f), 1e-3)), 2) for f in p.factors])
    for r in E5_R: print("contest", r, show(contest(r, True)))
    print("2e1h", show(two_easy_one_hard()))

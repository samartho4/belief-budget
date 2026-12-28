"""Checks of the filter and the sampler against brute-force enumeration (numpy, float64).

The brute force shares no code with process.py: it enumerates every hidden path and every
emission path, adds up joint probabilities, and forms conditionals as ratios of marginals.
"""
import itertools
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np

from process import Factor, exact_predictions, sample_factor


def brute_marginals(n, eps, u, hard, T):
    """dict: prefix tuple -> P(x_1..x_t = prefix), for every t <= T."""
    P = defaultdict(float)
    for t in range(1, T + 1):
        for c in itertools.product(range(n), repeat=t):
            pc = 1.0 / n
            for a, b in zip(c[:-1], c[1:]):
                pc *= (1 - eps) if a == b else eps / (n - 1)
            for y in itertools.product(range(n), repeat=t):
                p = pc
                for ci, yi in zip(c, y):
                    p *= (1 - u) if ci == yi else u / (n - 1)
                if hard:
                    x, s = [], 0
                    for yi in y:
                        s = (s + yi) % n
                        x.append(s)
                    x = tuple(x)
                else:
                    x = y
                P[x] += p
    P[()] = 1.0
    return P


def check_filter(n, eps, u, hard, T):
    P = brute_marginals(n, eps, u, hard, T)
    seqs = np.array(list(itertools.product(range(n), repeat=T)))
    ours = np.asarray(exact_predictions(jnp.asarray(seqs), Factor(n, eps, u, hard)))
    worst = 0.0
    for i, s in enumerate(seqs):
        for t in range(T):
            past = tuple(int(v) for v in s[:t])
            for k in range(n):
                worst = max(worst, abs(P[past + (k,)] / P[past] - ours[i, t, k]))
    total = sum(P[tuple(int(v) for v in s)] for s in seqs)
    assert abs(total - 1) < 1e-10
    return worst


def check_sampler(n, eps, u, hard, T, N=400_000):
    """max |z| of empirical whole-sequence frequencies against the enumerated probabilities."""
    P = brute_marginals(n, eps, u, hard, T)
    x = np.asarray(sample_factor(jax.random.PRNGKey(0), Factor(n, eps, u, hard), N, T))
    idx = (x * (n ** np.arange(T)[::-1])).sum(1)
    cnt = np.bincount(idx, minlength=n**T)
    p = np.array([P[s] for s in itertools.product(range(n), repeat=T)])
    chi2 = ((cnt - N * p) ** 2 / (N * p)).sum()
    return chi2, n**T - 1


if __name__ == "__main__":
    print("filter vs brute force: max abs error")
    for n, eps, u, T in [(2, 0.03, 0.2749, 6), (2, 0.21, 0.0172, 6), (2, 0.02, 0.25, 6),
                         (2, 0.1, 0.5, 5), (3, 0.13, 0.4, 4), (4, 0.3, 0.6, 3)]:
        for hard in (False, True):
            e = check_filter(n, eps, u, hard, T)
            print(f"  n={n} eps={eps} u={u} hard={hard} T={T}: {e:.2e}")
            assert e < 2e-6
    # The real n=12 factor on length-3 sequences (12^6 ~ 3M enumerated terms)
    e = check_filter(12, 0.02, 0.6, False, 3)
    print(f"  n=12 eps=0.02 u=0.6 hard=False T=3: {e:.2e}")
    assert e < 2e-6
    print("sampler vs brute force: chi2 (dof)")
    for n, eps, u, T in [(2, 0.21, 0.0172, 5), (2, 0.02, 0.25, 5), (3, 0.13, 0.4, 4)]:
        for hard in (False, True):
            c, dof = check_sampler(n, eps, u, hard, T)
            z = (c - dof) / np.sqrt(2 * dof)
            print(f"  n={n} eps={eps} u={u} hard={hard} T={T}: chi2={c:.1f} dof={dof} z={z:+.2f}")
            assert z < 4
    print("all checks passed")

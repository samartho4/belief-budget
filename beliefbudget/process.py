"""Products of independent n-state switching processes, with exact Bayesian filters.

One factor has a hidden category c in {0..n-1}.
  * each step c jumps, with probability `eps`, to a uniformly random *other* category;
  * it emits y = c, or with probability `u` a uniformly random *other* symbol.
n = 2 is the noisy telegraph process and n = 3 is a Mess3-type process.

`hard=True` gives the computational twin: the observed symbol is the running sum
x_t = x_{t-1} + y_t (mod n), x_0 = 0.  The twin has exactly the same predictive information,
the same belief over c and the same number of read-out dimensions as the plain factor, but the
evidence y_t is only available after comparing neighbouring tokens.

A process is a list of factors. The observed token is the tuple of factor symbols, encoded as one
integer, so the model is never told that there are factors.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class Factor:
    n: int
    eps: float
    u: float
    hard: bool = False

    @property
    def a(self) -> float:
        """Second eigenvalue of the hidden chain: how much belief survives one step."""
        return 1.0 - self.eps * self.n / (self.n - 1)

    @property
    def kappa(self) -> float:
        """p(next y) - 1/n = kappa * (predictive belief - 1/n)."""
        return 1.0 - self.u * self.n / (self.n - 1)

    @property
    def dims(self) -> int:
        return self.n - 1

    def dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Process:
    factors: tuple

    @property
    def ns(self):
        return tuple(f.n for f in self.factors)

    @property
    def V(self) -> int:
        return int(np.prod(self.ns))

    @property
    def K(self) -> int:
        return len(self.factors)

    @property
    def D(self) -> int:
        """Read-out dimensions needed for exact prediction."""
        return sum(f.dims for f in self.factors)

    # ---- token encoding -------------------------------------------------------------
    def encode(self, xs: Sequence[np.ndarray]) -> np.ndarray:
        tok = np.zeros_like(xs[0])
        for f, x in zip(self.factors, xs):
            tok = tok * f.n + x
        return tok

    def digits(self) -> np.ndarray:
        """(V, K) table: factor symbols of every composite token."""
        grids = np.meshgrid(*[np.arange(n) for n in self.ns], indexing="ij")
        return np.stack([g.reshape(-1) for g in grids], axis=1)

    # ---- sampling -------------------------------------------------------------------
    def sample_factors(self, B: int, T: int, rng: np.random.Generator):
        ys, xs, cs = [], [], []
        for f in self.factors:
            jump = rng.random((B, T)) < f.eps
            jump[:, 0] = False
            step = np.where(jump, rng.integers(1, f.n, (B, T)), 0) if f.n > 1 else 0
            c = (rng.integers(0, f.n, (B, 1)) + np.cumsum(step, axis=1)) % f.n
            err = rng.random((B, T)) < f.u
            y = (c + np.where(err, rng.integers(1, f.n, (B, T)), 0)) % f.n
            x = np.cumsum(y, axis=1) % f.n if f.hard else y
            cs.append(c); ys.append(y); xs.append(x)
        return xs, ys, cs

    def sample(self, B: int, T: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        xs, ys, cs = self.sample_factors(B, T, rng)
        return dict(tokens=self.encode(xs), xs=xs, ys=ys, cs=cs)

    # ---- exact inference -------------------------------------------------------------
    def filter(self, xs):
        """Exact predictions before each token.

        Returns per factor: `eta` (B,T,n) belief over the category that emits token t given
        tokens < t, and `p` (B,T,n) the exact next-symbol distribution for the *observed* symbol.
        """
        etas, ps = [], []
        for f, x in zip(self.factors, xs):
            etas_f, ps_f = factor_filter(f, x)
            etas.append(etas_f); ps.append(ps_f)
        return etas, ps

    def joint(self, ps):
        """(B,T,V) exact next-token distribution from the factor distributions."""
        out = ps[0]
        for p in ps[1:]:
            out = (out[..., :, None] * p[..., None, :]).reshape(*out.shape[:-1], -1)
        return out


def factor_filter(f: Factor, x: np.ndarray):
    B, T = x.shape
    n = f.n
    y = np.diff(x, axis=1, prepend=0) % n if f.hard else x
    eta = np.full((B, n), 1.0 / n)
    etas = np.empty((B, T, n)); ps = np.empty((B, T, n))
    prev = np.zeros(B, dtype=int)
    idx = np.arange(n)
    for t in range(T):
        etas[:, t] = eta
        py = f.kappa * eta + (1 - f.kappa) / n
        if f.hard:
            ps[:, t] = np.take_along_axis(py, (idx[None, :] - prev[:, None]) % n, axis=1)
            prev = x[:, t]
        else:
            ps[:, t] = py
        like = np.full((B, n), f.u / (n - 1))
        like[np.arange(B), y[:, t]] = 1 - f.u
        post = eta * like
        post /= post.sum(1, keepdims=True)
        eta = f.a * post + (1 - f.a) / n
    return etas, ps


# ---- information quantities (nats per token) -------------------------------------------------
def kl(p, q, axis=-1):
    return np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))), 0.0), axis=axis)


def factor_stats(f: Factor, T: int = 32, B: int = 20000, seed: int = 1):
    """Monte-Carlo value, belief variance etc. of one factor, averaged over positions 0..T-1."""
    proc = Process((f,))
    d = proc.sample(B, T, seed)
    etas, ps = proc.filter(d["xs"])
    eta, p = etas[0], ps[0]
    n = f.n
    unif = np.full(n, 1.0 / n)
    value = kl(p, unif).mean()
    lam = ((p - 1 / n) ** 2).sum(-1).mean() * n / (n - 1)   # per-dimension squared maximal correlation
    belief_var = ((eta - 1 / n) ** 2).sum(-1).mean()
    return dict(value=float(value), lam=float(lam), belief_var=float(belief_var),
                belief_var_per_dim=float(belief_var / (n - 1)))

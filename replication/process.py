"""Two-factor hidden-category process: sampler and exact Bayesian filter (JAX).

A factor is (n, eps, u, hard).
  c_1 ~ Uniform{0..n-1};  c_{t+1} = c_t w.p. 1-eps, else a uniformly random OTHER category
  y_t = c_t w.p. 1-u, else a uniformly random OTHER symbol
  plain: x_t = y_t          hard: x_t = (x_{t-1} + y_t) mod n, x_0 = 0
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Factor(NamedTuple):
    n: int
    eps: float
    u: float
    hard: bool = False


def sample_factor(key, f: Factor, batch: int, T: int, u=None):
    """x of shape (batch, T). `u` may override f.u (possibly a traced value)."""
    u = f.u if u is None else u
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    c1 = jax.random.randint(k1, (batch, 1), 0, f.n)
    # a jump to a uniformly random other category == adding a uniform nonzero offset mod n
    jump = (jax.random.uniform(k2, (batch, T - 1)) < f.eps).astype(jnp.int32)
    jump_off = jax.random.randint(k3, (batch, T - 1), 1, f.n)
    c = jnp.concatenate([c1, c1 + jnp.cumsum(jump * jump_off, axis=1)], axis=1) % f.n
    flip = (jax.random.uniform(k4, (batch, T)) < u).astype(jnp.int32)
    flip_off = jax.random.randint(k5, (batch, T), 1, f.n)
    y = (c + flip * flip_off) % f.n
    return jnp.cumsum(y, axis=1) % f.n if f.hard else y


def matrices(f: Factor, u=None):
    u = f.u if u is None else u
    eye = jnp.eye(f.n)
    trans = (1 - f.eps) * eye + f.eps / (f.n - 1) * (1 - eye)
    emit = (1 - u) * eye + u / (f.n - 1) * (1 - eye)  # emit[c, y]
    return trans, emit


def exact_predictions(x, f: Factor, u=None):
    """p(x_t | x_1..x_{t-1}) for every t; x (batch, T) int -> (batch, T, n)."""
    trans, emit = matrices(f, u)
    prev = jnp.concatenate([jnp.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
    y = (x - prev) % f.n if f.hard else x

    def step(prior, y_t):
        pred = prior @ emit  # p(y_t | past)
        post = prior * emit[:, y_t].T
        post = post / post.sum(-1, keepdims=True)
        return post @ trans, pred

    prior0 = jnp.full((x.shape[0], f.n), 1.0 / f.n)
    _, pred_y = jax.lax.scan(step, prior0, y.T)
    pred_y = jnp.swapaxes(pred_y, 0, 1)  # (batch, T, n), indexed by y
    if not f.hard:
        return pred_y
    # p(x_t = k) = p(y_t = k - x_{t-1})
    k = jnp.arange(f.n)[None, None, :]
    return jnp.take_along_axis(pred_y, (k - prev[..., None]) % f.n, axis=-1)


def sample_pair(key, f1: Factor, f2: Factor, batch: int, T: int, u1=None):
    """tokens (batch, T) in [0, n1*n2) and the two streams."""
    k1, k2 = jax.random.split(key)
    x1 = sample_factor(k1, f1, batch, T, u=u1)
    x2 = sample_factor(k2, f2, batch, T)
    return x1 * f2.n + x2, x1, x2


def kl(p, logq):
    return (p * (jnp.log(p) - logq)).sum(-1)


def info(p):
    """KL(p || uniform)"""
    return (p * jnp.log(p)).sum(-1) + jnp.log(p.shape[-1])

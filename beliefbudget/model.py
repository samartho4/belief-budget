"""A small decoder-only transformer whose only narrow part is the residual stream.

Head size, number of heads and MLP size are fixed and do not shrink with `d`, so changing `d`
changes only how much can be carried in the residual stream.  By default there is no LayerNorm
(LayerNorm removes directions, which matters when d is 1-6) and positions enter through a learned
relative bias in the attention scores, so they use no residual dimensions.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import partial
from typing import Optional
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class ModelCfg:
    V: int
    d: int
    L: int = 2
    H: int = 4
    dh: int = 8
    m: int = 64
    T: int = 32
    pos: str = "rel"            # "rel" | "abs"
    norm: str = "none"          # "none" | "ln" (pre-norm LayerNorm + final LayerNorm)
    channel: bool = False       # noisy channel after the last block, then an MLP decoder
    dec_m: int = 128            # decoder width when channel=True


def init(key, c: ModelCfg):
    ks = iter(jax.random.split(key, 8 * c.L + 12))
    g = lambda shape, s: s * jax.random.normal(next(ks), shape)
    p = {"E": g((c.V + 1, c.d), 0.3)}
    if c.pos == "abs":
        p["P"] = g((c.T, c.d), 0.3)
    blocks = []
    for _ in range(c.L):
        b = dict(
            Q=g((c.H, c.d, c.dh), 1 / jnp.sqrt(c.d)),
            K=g((c.H, c.d, c.dh), 1 / jnp.sqrt(c.d)),
            O=g((c.H, c.d, c.dh), 1 / jnp.sqrt(c.d)),       # value projection
            R=g((c.H, c.dh, c.d), 0.5 / jnp.sqrt(c.dh * c.H)),
            W1=g((c.d, c.m), 1 / jnp.sqrt(c.d)),
            b1=g((c.m,), 0.5),
            W2=g((c.m, c.d), 0.5 / jnp.sqrt(c.m)),
            b2=jnp.zeros((c.d,)),
        )
        if c.pos == "rel":
            # heads start with different recency slopes so they can specialise in time scales
            slopes = jnp.linspace(0.0, 1.0, c.H)[:, None]
            b["rel"] = -slopes * jnp.arange(c.T)[None, :] + g((c.H, c.T), 0.1)
        if c.norm == "ln":
            b.update(g1=jnp.ones(c.d), o1=jnp.zeros(c.d), g2=jnp.ones(c.d), o2=jnp.zeros(c.d))
        blocks.append(b)
    p["blocks"] = blocks
    if c.norm == "ln":
        p["gf"], p["of"] = jnp.ones(c.d), jnp.zeros(c.d)
    if c.channel:
        p["D1"] = g((c.d, c.dec_m), 1 / jnp.sqrt(c.d)); p["e1"] = g((c.dec_m,), 0.5)
        p["D2"] = g((c.dec_m, c.V), 0.5 / jnp.sqrt(c.dec_m))
    else:
        p["U"] = g((c.d, c.V), 0.3 / jnp.sqrt(c.d))
    p["bU"] = jnp.zeros((c.V,))
    return p


def _ln(x, g, o):
    x = x - x.mean(-1, keepdims=True)
    return x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * g + o


def encode(p, tok_in, c: ModelCfg, keep=False):
    """tok_in: (B,T) with BOS = V in column 0. Returns the final residual stream (B,T,d)."""
    B, T = tok_in.shape
    r = p["E"][tok_in]
    if c.pos == "abs":
        r = r + p["P"][None, :T]
    lag = jnp.arange(T)[:, None] - jnp.arange(T)[None, :]
    mask = lag < 0
    kept = [r]
    for b in p["blocks"]:
        x = _ln(r, b["g1"], b["o1"]) if c.norm == "ln" else r
        q = jnp.einsum("btd,hde->bhte", x, b["Q"])
        k = jnp.einsum("btd,hde->bhte", x, b["K"])
        v = jnp.einsum("btd,hde->bhte", x, b["O"])
        s = jnp.einsum("bhte,bhse->bhts", q, k) / jnp.sqrt(c.dh)
        if c.pos == "rel":
            s = s + b["rel"][:, jnp.clip(lag, 0)]
        s = jnp.where(mask, -1e9, s)
        a = jax.nn.softmax(s, -1)
        r = r + jnp.einsum("bhts,bhse,hed->btd", a, v, b["R"])
        kept.append(r)
        x = _ln(r, b["g2"], b["o2"]) if c.norm == "ln" else r
        r = r + jax.nn.relu(x @ b["W1"] + b["b1"]) @ b["W2"] + b["b2"]
        kept.append(r)
    if c.norm == "ln":
        r = _ln(r, p["gf"], p["of"])
    return (r, kept) if keep else r


def channel_encode(p, tok_in, c, snr):
    """Residual stream rescaled so that its mean power is `snr` (noise has unit variance)."""
    r = encode(p, tok_in, c)
    return r * jnp.sqrt(snr / ((r ** 2).sum(-1).mean() + 1e-9))


def decode(p, r, c: ModelCfg):
    if c.channel:
        return jax.nn.relu(r @ p["D1"] + p["e1"]) @ p["D2"] + p["bU"]
    return r @ p["U"] + p["bU"]


def logits(p, tok_in, c: ModelCfg, snr=None, key=None):
    if c.channel:
        z = channel_encode(p, tok_in, c, snr)
        z = z + jax.random.normal(key, z.shape)
        return decode(p, z, c)
    return decode(p, encode(p, tok_in, c), c)

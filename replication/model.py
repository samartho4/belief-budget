"""Decoder-only transformer with a restricted channel between the residual stream and the logits.

2 layers, 4 heads of size 4, 64-unit ReLU MLP, residual width d, no LayerNorm. Position enters
only through a learned additive bias on the attention logits (per layer, per head, per lag).

Choices the spec leaves open (all listed in the report):
  * Q, K, V, O projections have no bias; both MLP layers do.
  * the output vocabulary is the n1*n2 pairs (BOS is an input-only token).
  * LeCun-normal weights, embeddings N(0, 1/d), zero biases.

readout:
  "linear"  final stream -> logits (linear + bias)
  "rank1"   final stream -> 1 number (linear, no bias) -> logits (linear + bias)
  "noisy"   rescale stream to mean squared norm S, add N(0, I), 128-unit ReLU MLP -> logits
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

LAYERS, HEADS, HEAD_DIM, MLP = 2, 4, 4, 64


class ModelCfg(NamedTuple):
    d: int
    vocab: int  # n1*n2; BOS has input id == vocab
    T: int = 32
    readout: str = "linear"
    S: float = 0.0
    dec_hidden: int = 128


def lecun(key, shape, fan_in):
    return jax.random.normal(key, shape) / jnp.sqrt(fan_in)


def init_params(key, cfg: ModelCfg):
    d, V = cfg.d, cfg.vocab
    keys = iter(jax.random.split(key, 6 * LAYERS + 4))
    p = {"emb": lecun(next(keys), (V + 1, d), d), "layers": []}
    for _ in range(LAYERS):
        p["layers"].append({
            "q": lecun(next(keys), (d, HEADS, HEAD_DIM), d),
            "k": lecun(next(keys), (d, HEADS, HEAD_DIM), d),
            "v": lecun(next(keys), (d, HEADS, HEAD_DIM), d),
            "o": lecun(next(keys), (HEADS, HEAD_DIM, d), HEADS * HEAD_DIM),
            "lag": jnp.zeros((HEADS, cfg.T)),
            "w1": lecun(next(keys), (d, MLP), d), "b1": jnp.zeros(MLP),
            "w2": lecun(next(keys), (MLP, d), MLP), "b2": jnp.zeros(d),
        })
    if cfg.readout == "linear":
        p["out"] = {"w": lecun(next(keys), (d, V), d), "b": jnp.zeros(V)}
    elif cfg.readout == "rank1":
        p["out"] = {"down": lecun(next(keys), (d, 1), d), "w": lecun(next(keys), (1, V), 1), "b": jnp.zeros(V)}
    elif cfg.readout == "noisy":
        H = cfg.dec_hidden
        p["out"] = {"w1": lecun(next(keys), (d, H), d), "b1": jnp.zeros(H),
                    "w2": lecun(next(keys), (H, V), H), "b2": jnp.zeros(V)}
    else:
        raise ValueError(cfg.readout)
    return p


def final_stream(p, inp, cfg: ModelCfg):
    """inp (B, T) ints -> residual stream after the last block, (B, T, d)."""
    T = inp.shape[1]
    i = jnp.arange(T)
    lag = i[:, None] - i[None, :]           # query position - key position
    causal = lag >= 0
    lag = jnp.where(causal, lag, 0)
    r = p["emb"][inp]
    for L in p["layers"]:
        q = jnp.einsum("btd,dhk->bhtk", r, L["q"])
        k = jnp.einsum("btd,dhk->bhtk", r, L["k"])
        v = jnp.einsum("btd,dhk->bhtk", r, L["v"])
        a = jnp.einsum("bhqk,bhsk->bhqs", q, k) / jnp.sqrt(HEAD_DIM) + L["lag"][:, lag]
        a = jax.nn.softmax(jnp.where(causal, a, -1e9), axis=-1)
        z = jnp.einsum("bhqs,bhsk->bhqk", a, v)
        r = r + jnp.einsum("bhqk,hkd->bqd", z, L["o"])
        r = r + jax.nn.relu(r @ L["w1"] + L["b1"]) @ L["w2"] + L["b2"]
    return r


def logits_fn(p, inp, cfg: ModelCfg, noise_key=None):
    r = final_stream(p, inp, cfg)
    o = p["out"]
    if cfg.readout == "linear":
        return r @ o["w"] + o["b"]
    if cfg.readout == "rank1":
        return (r @ o["down"]) @ o["w"] + o["b"]
    power = jnp.mean(jnp.sum(r**2, axis=-1))
    h = r * jnp.sqrt(cfg.S / power) + jax.random.normal(noise_key, r.shape)
    return jax.nn.relu(h @ o["w1"] + o["b1"]) @ o["w2"] + o["b2"]


def with_bos(x, cfg: ModelCfg):
    bos = jnp.full((x.shape[0], 1), cfg.vocab, dtype=x.dtype)
    return jnp.concatenate([bos, x[:, :-1]], axis=1)

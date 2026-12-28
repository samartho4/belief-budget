"""Training (vmap over seeds, scan over steps) and evaluation of one condition."""
import time
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

from model import ModelCfg, init_params, logits_fn, with_bos
from process import Factor, exact_predictions, info, kl, sample_pair

T = 32


class Condition(NamedTuple):
    name: str
    f1: Factor
    f2: Factor
    d: int
    seeds: int
    steps: int = 6000
    readout: str = "linear"
    S: float = 0.0
    noise_first: int = 0  # number of initial steps in which factor 1 is pure noise (u = (n-1)/n)


class Opt(NamedTuple):
    peak_lr: float = 5e-3
    warmup: int = 200
    batch: int = 64
    clip: float = 1.0
    end_frac: float = 0.0  # final lr / peak lr


EVAL_SEQS = 4096
EVAL_NOISE_DRAWS = 8


def lr_schedule(opt: Opt, steps):
    return optax.warmup_cosine_decay_schedule(0.0, opt.peak_lr, opt.warmup, steps, opt.peak_lr * opt.end_frac)


def make_eval(cond: Condition, cfg: ModelCfg, n_seqs, seed):
    """Fixed held-out set with exact targets; returns fn(params, key) -> dict of scalars."""
    x, x1, x2 = sample_pair(jax.random.PRNGKey(seed), cond.f1, cond.f2, n_seqs, T)
    p1, p2 = exact_predictions(x1, cond.f1), exact_predictions(x2, cond.f2)
    info1, info2 = info(p1).mean(), info(p2).mean()
    joint = (p1[..., :, None] * p2[..., None, :]).reshape(n_seqs, T, -1)
    inp = with_bos(x, cfg)
    n1, n2 = cond.f1.n, cond.f2.n
    draws = EVAL_NOISE_DRAWS if cond.readout == "noisy" else 1

    def one_draw(params, key):
        logq = jax.nn.log_softmax(logits_fn(params, inp, cfg, key))
        lq = logq.reshape(n_seqs, T, n1, n2)
        kl1 = kl(p1, jax.nn.logsumexp(lq, axis=3))
        kl2 = kl(p2, jax.nn.logsumexp(lq, axis=2))
        klj = kl(joint, logq)
        return jnp.stack([kl1.mean(), kl2.mean(), klj.mean()])

    def ev(params, key):
        m = jax.lax.map(lambda k: one_draw(params, k), jax.random.split(key, draws)).mean(0)
        return {"kl1": m[0], "kl2": m[1], "kl_joint": m[2],
                "ret1": 1 - m[0] / info1, "ret2": 1 - m[1] / info2}

    return ev, float(info1), float(info2)


def model_cfg(cond: Condition):
    return ModelCfg(d=cond.d, vocab=cond.f1.n * cond.f2.n, T=T, readout=cond.readout, S=cond.S)


def run_condition(cond: Condition, opt: Opt = Opt(), chunk=500, base_seed=0, verbose=True):
    cfg = model_cfg(cond)
    tx = optax.chain(optax.clip_by_global_norm(opt.clip), optax.adam(lr_schedule(opt, cond.steps)))
    pure_noise = (cond.f1.n - 1) / cond.f1.n

    def loss_fn(params, key, u1):
        kd, kn = jax.random.split(key)
        x, _, _ = sample_pair(kd, cond.f1, cond.f2, opt.batch, T, u1=u1)
        logq = jax.nn.log_softmax(logits_fn(params, with_bos(x, cfg), cfg, kn))
        return -jnp.take_along_axis(logq, x[..., None], axis=-1).mean()

    def step(carry, i):
        params, state, key = carry
        u1 = jnp.where(i < cond.noise_first, pure_noise, cond.f1.u)
        loss, g = jax.value_and_grad(loss_fn)(params, jax.random.fold_in(key, i), u1)
        upd, state = tx.update(g, state, params)
        return (optax.apply_updates(params, upd), state, key), loss

    seeds = jnp.arange(base_seed, base_seed + cond.seeds)
    keys = jax.vmap(jax.random.PRNGKey)(seeds)
    k_init, k_train = jnp.moveaxis(jax.vmap(jax.random.split)(keys), 1, 0)
    params = jax.vmap(lambda k: init_params(k, cfg))(k_init)
    state = jax.vmap(tx.init)(params)

    run_chunk = jax.jit(jax.vmap(lambda c, i: jax.lax.scan(step, c, i), in_axes=(0, None)))
    ev_small, _, _ = make_eval(cond, cfg, 1024, seed=777_001)
    ev_big, info1, info2 = make_eval(cond, cfg, EVAL_SEQS, seed=777_002)
    j_small, j_big = jax.jit(jax.vmap(ev_small)), jax.jit(jax.vmap(ev_big))
    k_eval = jax.vmap(lambda k: jax.random.fold_in(k, 10**6))(k_train)

    t0, losses, traj = time.time(), [], []

    def snap(s):
        e = {k: np.asarray(v).tolist() for k, v in j_small(params, k_eval).items()}
        traj.append({"step": s, **e})

    snap(0)
    carry = (params, state, k_train)
    for s in range(0, cond.steps, chunk):
        idx = jnp.arange(s, min(s + chunk, cond.steps))
        carry, l = run_chunk(carry, idx)
        params = carry[0]
        losses.append(np.asarray(l))
        snap(int(idx[-1]) + 1)
        if verbose:
            r = traj[-1]
            print(f"  [{cond.name}] step {r['step']:5d} loss {np.asarray(l).mean(1).round(4).tolist()} "
                  f"ret1 {np.round(r['ret1'], 3).tolist()} ret2 {np.round(r['ret2'], 3).tolist()} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    final = {k: np.asarray(v).astype(float).tolist() for k, v in j_big(params, k_eval).items()}
    losses = np.concatenate(losses, axis=1)  # (seeds, steps)
    w = 100
    loss_curve = losses[:, : losses.shape[1] // w * w].reshape(cond.seeds, -1, w).mean(-1)
    res = {
        "condition": cond._asdict() | {"f1": cond.f1._asdict(), "f2": cond.f2._asdict()},
        "opt": opt._asdict(),
        "seeds": np.asarray(seeds).tolist(),
        "info1_eval": info1, "info2_eval": info2,
        "retention_1": final["ret1"], "retention_2": final["ret2"],
        "kl1": final["kl1"], "kl2": final["kl2"], "excess_loss_joint": final["kl_joint"],
        "trajectory": traj,
        "loss_curve_mean100": loss_curve.round(5).tolist(),
        "wall_seconds": time.time() - t0,
    }
    return res, params

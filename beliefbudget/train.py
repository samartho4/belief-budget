"""Train many small transformers at once (vmap over seeds and over process parameters).

Training is ordinary next-token cross-entropy on freshly sampled sequences.  Evaluation is exact:
the model's next-token distribution is compared with the Bayes-optimal one from the HMM filter.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import partial
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from .process import Factor, Process, kl
from . import model as M


def sample_tokens(key, eps, u, ns, hards, B, T):
    """JAX sampler; same law as Process.sample (tested). eps, u: arrays (K,)."""
    tok = jnp.zeros((B, T), jnp.int32)
    keys = jax.random.split(key, len(ns))
    for k, (n, hard) in enumerate(zip(ns, hards)):
        k0, k1 = jax.random.split(keys[k])
        U = jax.random.uniform(k1, (2, B, T))
        c0 = jax.random.randint(k0, (B, 1), 0, n)
        # a uniform draw below eps is itself uniform on [0, eps): reuse it to pick the target
        jump = U[0] < eps[k]
        jump = jump.at[:, 0].set(False)
        step = jnp.where(jump, 1 + jnp.minimum((U[0] / eps[k] * (n - 1)).astype(jnp.int32), n - 2), 0)
        c = (c0 + jnp.cumsum(step, 1)) % n
        err = U[1] < u[k]
        off = jnp.where(err, 1 + jnp.minimum((U[1] / u[k] * (n - 1)).astype(jnp.int32), n - 2), 0)
        y = (c + off) % n
        x = jnp.cumsum(y, 1) % n if hard else y
        tok = tok * n + x
    return tok


@dataclass(frozen=True)
class TrainCfg:
    steps: int = 6000
    B: int = 128
    lr: float = 5e-3
    lr_end: float = 0.02        # final lr as a fraction of lr (cosine)
    warmup: int = 100
    clip: float = 1.0
    chunk: int = 500


def with_bos(tok, V):
    return jnp.concatenate([jnp.full((tok.shape[0], 1), V, tok.dtype), tok[:, :-1]], 1)


def make_step(mc: M.ModelCfg, tc: TrainCfg, ns, hards):
    sched = optax.warmup_cosine_decay_schedule(0.0, tc.lr, tc.warmup, tc.steps, tc.lr * tc.lr_end)
    opt = optax.chain(optax.clip_by_global_norm(tc.clip), optax.adam(sched, b1=0.9, b2=0.98))

    def loss_fn(p, key, eps, u, snr):
        k1, k2 = jax.random.split(key)
        tok = sample_tokens(k1, eps, u, ns, hards, tc.B, mc.T)
        lg = M.logits(p, with_bos(tok, mc.V), mc, snr, k2)
        return optax.softmax_cross_entropy_with_integer_labels(lg, tok).mean()

    def step(carry, key, eps, u, snr):
        p, s = carry
        l, g = jax.value_and_grad(loss_fn)(p, key, eps, u, snr)
        up, s = opt.update(g, s, p)
        return (optax.apply_updates(p, up), s), l

    def chunk(p, s, key, eps, u, snr):
        keys = jax.random.split(key, tc.chunk)
        (p, s), l = jax.lax.scan(lambda c, k: step(c, k, eps, u, snr), (p, s), keys)
        return p, s, l.mean()

    return opt, jax.jit(jax.vmap(chunk))


# ---------------------------------------------------------------- exact evaluation
class Evaluator:
    """Exact per-factor loss of a batch of models on a fixed set of contexts."""

    def __init__(self, proc: Process, T: int, B: int = 2048, seed: int = 12345):
        d = proc.sample(B, T, seed)
        self.proc, self.T, self.B = proc, T, B
        self.tok = d["tokens"].astype(np.int32)
        self.xs = d["xs"]
        self.etas, self.ps = proc.filter(d["xs"])
        self.values = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in self.ps])
        self.joint = proc.joint(self.ps)
        self.digits = proc.digits()
        self.tok_in = np.concatenate([np.full((B, 1), proc.V, np.int32), self.tok[:, :-1]], 1)

    def marginals(self, q):
        """(..., V) -> list of (..., n_k)"""
        shape = q.shape[:-1] + self.proc.ns
        qq = q.reshape(shape)
        K = self.proc.K; lead = q.ndim - 1
        return [qq.sum(axis=tuple(lead + j for j in range(K) if j != k)) for k in range(K)]

    def score(self, q):
        """q: (B,T,V) model distribution. Returns excess loss, per-factor retention, etc."""
        q = np.asarray(q, np.float64); q = q / q.sum(-1, keepdims=True)
        excess = kl(self.joint, q).mean()
        qk = self.marginals(q)
        klk = np.array([kl(p, r).mean() for p, r in zip(self.ps, qk)])
        ret = 1 - klk / self.values
        return dict(excess=float(excess), frac=float(1 - excess / self.values.sum()),
                    kl_factor=klk.tolist(), retention=ret.tolist(), cross=float(excess - klk.sum()))


def batched_probs(mc: M.ModelCfg, n_noise: int = 1):
    @jax.jit
    def f(p, tok_in, snr, key):
        if not mc.channel:
            return jax.nn.softmax(M.logits(p, tok_in, mc), -1)
        # The decoder sees one noisy draw; average the *score*, not the probabilities, over draws.
        return jax.nn.softmax(M.logits(p, tok_in, mc, snr, key), -1)
    return f


def train_batch(procs, seeds, mc: M.ModelCfg, tc: TrainCfg, snrs=None, evals=(), log=None, eval_B=2048,
                return_params=True):
    """Train len(procs) models in parallel. All processes must share (n, hard) structure.

    evals: steps (multiples of tc.chunk) at which to score all models; the last step is always scored.
    """
    ns, hards = procs[0].ns, tuple(f.hard for f in procs[0].factors)
    assert all(p.ns == ns and tuple(f.hard for f in p.factors) == hards for p in procs)
    N = len(procs)
    eps = jnp.array([[f.eps for f in p.factors] for p in procs], jnp.float32)
    u = jnp.array([[f.u for f in p.factors] for p in procs], jnp.float32)
    snr = jnp.array(snrs if snrs is not None else [1.0] * N, jnp.float32)
    opt, chunk = make_step(mc, tc, ns, hards)
    params = jax.vmap(lambda k: M.init(k, mc))(jnp.stack([jax.random.PRNGKey(1000 + s) for s in seeds]))
    state = jax.vmap(opt.init)(params)
    keys = jnp.stack([jax.random.PRNGKey(77_000 + s) for s in seeds])
    evs = {}
    probs = batched_probs(mc)
    cache = {}
    def evaluator(proc):
        if proc not in cache:
            cache[proc] = Evaluator(proc, mc.T, eval_B)
        return cache[proc]
    hist = []
    t0 = time.time()
    n_chunks = tc.steps // tc.chunk
    for c in range(n_chunks + 1):
        step = c * tc.chunk
        if step in evals or c == n_chunks:
            row = []
            for i, pr in enumerate(procs):
                ev = evaluator(pr)
                pi = jax.tree.map(lambda a: a[i], params)
                if mc.channel:
                    rs = [ev.score(probs(pi, ev.tok_in, snr[i], jax.random.PRNGKey(5 + j))) for j in range(4)]
                    r = {k: (np.mean([x[k] for x in rs], 0).tolist()) for k in rs[0]}
                else:
                    r = ev.score(probs(pi, ev.tok_in, snr[i], jax.random.PRNGKey(0)))
                r["step"] = step
                row.append(r)
            hist.append(row)
        if c == n_chunks:
            break
        ks = jax.vmap(lambda k: jax.random.fold_in(k, c))(keys)
        params, state, l = chunk(params, state, ks, eps, u, snr)
        if log:
            log(f"step {step + tc.chunk} loss {np.asarray(l).round(4).tolist()} {time.time() - t0:.0f}s")
    return dict(hist=hist, params=params if return_params else None,
                values=[evaluator(p).values.tolist() for p in procs], seconds=time.time() - t0)

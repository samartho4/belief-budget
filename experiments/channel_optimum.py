"""Best possible use of the actual noisy channel, one position at a time, with beliefs given for free.

Rate-distortion theory assumes coding over long blocks. A network has to code each position separately
through 16 noisy numbers. Here an MLP receives the exact predictions (no transformer, nothing to
compute) and is optimised for the same channel and decoder. It separates two explanations of any
mismatch with rate-distortion: the transformer being sub-optimal, or the theory being too idealised.
"""
import json, os, sys, time
import numpy as np, jax, jax.numpy as jnp, optax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from beliefbudget import ctrain as CT, theory as Th


def run(proc, snr, seed, d=16, h=128, steps=5000, B=2048):
    tr = CT.Evaluator(proc, spec.T, B=2048, seed=9000 + seed); te = CT.Evaluator(proc, spec.T, B=512, seed=4242)
    f = lambda ev: (jnp.asarray(Th.logit_coords([p.reshape(-1, p.shape[-1]) for p in ev.ps]), jnp.float32), jnp.asarray(ev.joint.reshape(-1, proc.V), jnp.float32))
    X, P = f(tr); Xt, _ = f(te); D = X.shape[1]
    k = jax.random.split(jax.random.PRNGKey(seed), 8); g = lambda i, s, a: a * jax.random.normal(k[i], s)
    p = dict(A=g(0, (D, h), D ** -.5), a=g(1, (h,), .5), B=g(2, (h, d), h ** -.5), C=g(3, (d, h), d ** -.5), c=g(4, (h,), .5), D=g(5, (h, proc.V), .5 * h ** -.5), e=jnp.zeros(proc.V))
    enc = lambda p, x: jax.nn.relu(x @ p["A"] + p["a"]) @ p["B"]
    dec = lambda p, z: jax.nn.relu(z @ p["C"] + p["c"]) @ p["D"] + p["e"]

    def loss(p, key):
        k1, k2 = jax.random.split(key); i = jax.random.randint(k1, (B,), 0, len(X)); z = enc(p, X[i])
        z = z * jnp.sqrt(snr / ((z ** 2).sum(-1).mean() + 1e-9))
        return -(P[i] * jax.nn.log_softmax(dec(p, z + jax.random.normal(k2, z.shape)))).sum(-1).mean()
    opt = optax.adam(optax.cosine_decay_schedule(3e-3, steps)); s = opt.init(p)

    @jax.jit
    def chunk(p, s, keys):
        def st(c, k):
            l, gr = jax.value_and_grad(loss)(c[0], k); u, s2 = opt.update(gr, c[1]); return (optax.apply_updates(c[0], u), s2), l
        return jax.lax.scan(st, (p, s), keys)
    for j in range(steps // 500):
        (p, s), l = chunk(p, s, jax.random.split(jax.random.PRNGKey(1000 * seed + j), 500))
    z = enc(p, Xt); z = z * jnp.sqrt(snr / (z ** 2).sum(-1).mean()); out = []
    for j in range(4):
        q = jax.nn.softmax(dec(p, z + jax.random.normal(jax.random.PRNGKey(50 + j), z.shape)))
        out.append(te.score(np.asarray(q).reshape(te.joint.shape)))
    return dict(snr=snr, seed=seed, frac=float(np.mean([o["frac"] for o in out])), retention=np.mean([o["retention"] for o in out], 0).tolist())


if __name__ == "__main__":
    res = []
    for q in (0.5, 1, 2, 4, 8, 16, 32):
        for s in range(2):
            t = time.time(); r = run(spec.dims_vs_bits(), float(q), s); res.append(r)
            print(q, s, round(r["frac"], 3), np.round(r["retention"], 3), round(time.time() - t, 1), "s", flush=True)
    json.dump(res, open(os.path.join(spec.RES, "channel_optimum.json"), "w"))

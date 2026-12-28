"""Checks of the model and of the outcome measure."""
import jax
import jax.numpy as jnp
import numpy as np

from model import ModelCfg, final_stream, init_params, logits_fn, with_bos
from process import Factor, exact_predictions, info, kl, sample_pair

T = 32


def test_causal():
    for readout, d in [("linear", 1), ("linear", 4), ("rank1", 8)]:
        cfg = ModelCfg(d=d, vocab=24, readout=readout)
        p = init_params(jax.random.PRNGKey(0), cfg)
        x = jax.random.randint(jax.random.PRNGKey(1), (4, T), 0, 24)
        a = logits_fn(p, with_bos(x, cfg), cfg)
        for t in (0, 5, 30):
            # changing x_t (0-based) may only change predictions of x_{t+1} and later
            x2 = x.at[:, t].set((x[:, t] + 7) % 24)
            b = logits_fn(p, with_bos(x2, cfg), cfg)
            diff = np.abs(np.asarray(a - b)).max((0, 2))
            assert diff[: t + 1].max() < 1e-6, (t, diff)
            assert diff[t + 1:].max() > 1e-4, (t, diff)
    print("causality ok")


def reference_stream(p, inp, cfg):
    """Slow loop version of the transformer in numpy, to check the einsum version."""
    p = jax.tree.map(np.asarray, p)
    out = []
    for seq in np.asarray(inp):
        r = p["emb"][seq].astype(np.float64)
        for L in p["layers"]:
            new = np.zeros_like(r)
            for h in range(4):
                Q, K, V = r @ L["q"][:, h], r @ L["k"][:, h], r @ L["v"][:, h]
                for i in range(len(seq)):
                    s = np.array([Q[i] @ K[j] / 2.0 + L["lag"][h, i - j] for j in range(i + 1)])
                    a = np.exp(s - s.max())
                    a /= a.sum()
                    new[i] += (a @ V[: i + 1]) @ L["o"][h]
            r = r + new
            r = r + np.maximum(r @ L["w1"] + L["b1"], 0) @ L["w2"] + L["b2"]
        out.append(r)
    return np.stack(out)


def test_reference():
    for d in (1, 4):
        cfg = ModelCfg(d=d, vocab=24)
        p = init_params(jax.random.PRNGKey(3), cfg)
        for i, L in enumerate(p["layers"]):
            L["lag"] = jax.random.normal(jax.random.PRNGKey(10 + i), L["lag"].shape)
        inp = with_bos(jax.random.randint(jax.random.PRNGKey(4), (3, T), 0, 24), cfg)
        a, b = np.asarray(final_stream(p, inp, cfg)), reference_stream(p, inp, cfg)
        assert np.abs(a - b).max() / np.abs(b).max() < 1e-5
    print("matches loop reference")


def test_channel_power():
    cfg = ModelCfg(d=16, vocab=24, readout="noisy", S=2.0)
    p = init_params(jax.random.PRNGKey(0), cfg)
    # identity decoder: the first 16 hidden units are r+100, so that the channel output can be read back
    H = cfg.dec_hidden
    p["out"] = {"w1": jnp.eye(16, H), "b1": jnp.full(H, 100.0), "w2": jnp.eye(H, 24), "b2": jnp.zeros(24)}
    inp = with_bos(jax.random.randint(jax.random.PRNGKey(4), (2048, T), 0, 24), cfg)
    h = np.asarray(logits_fn(p, inp, cfg, jax.random.PRNGKey(9)))[..., :16] - 100
    r = np.asarray(final_stream(p, inp, cfg))
    sig = r * np.sqrt(2.0 / (r**2).sum(-1).mean())
    noise = h - sig
    assert abs((sig**2).sum(-1).mean() - 2.0) < 1e-4
    assert np.abs(noise.std((0, 1)) - 1).max() < 0.02 and np.abs(noise.mean((0, 1))).max() < 0.02
    c = np.corrcoef(noise.reshape(-1, 16).T) - np.eye(16)
    assert np.abs(c).max() < 0.02
    print("channel power and noise ok")


def test_outcome():
    f1, f2 = Factor(2, 0.02, 0.25, True), Factor(3, 0.1, 0.2)
    x, x1, x2 = sample_pair(jax.random.PRNGKey(0), f1, f2, 2000, T)
    assert ((x // 3 == x1) & (x % 3 == x2)).all()
    p1, p2 = exact_predictions(x1, f1), exact_predictions(x2, f2)
    q = (p1[..., :, None] * p2[..., None, :])
    m1, m2 = q.sum(-1), q.sum(-2)
    assert abs(float(1 - kl(p1, jnp.log(m1)).mean() / info(p1).mean()) - 1) < 1e-4
    assert abs(float(1 - kl(p2, jnp.log(m2)).mean() / info(p2).mean()) - 1) < 1e-4
    u = jnp.full_like(p2, 1 / 3)
    assert abs(float(1 - kl(p2, jnp.log(u)).mean() / info(p2).mean())) < 1e-4
    # the exact predictor's log loss equals its own mean entropy (calibration on samples)
    nll = -jnp.log(jnp.take_along_axis(q.reshape(2000, T, 6), x[..., None], -1)).mean()
    ent = -(q * jnp.log(q)).sum((-1, -2)).mean()
    assert abs(float(nll - ent)) < 0.01
    print("outcome measure ok")


if __name__ == "__main__":
    test_causal()
    test_reference()
    test_channel_power()
    test_outcome()

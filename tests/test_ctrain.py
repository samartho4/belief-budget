"""The C trainer must agree with JAX: same loss, same gradient, same probabilities; same sampler law."""
import os

import numpy as np
import pytest


def _has_avx512():
    """The C trainer is written with AVX-512 intrinsics (beliefbudget/ctrain.c)."""
    if os.environ.get("BELIEFBUDGET_SKIP_C"):
        return False
    try:
        with open("/proc/cpuinfo") as f:
            return "avx512f" in f.read()
    except OSError:
        return False


if not _has_avx512():
    pytest.skip("the C trainer needs an x86-64 CPU with AVX-512; see the README", allow_module_level=True)

import jax
import jax.numpy as jnp
import optax
import ctypes as C
from beliefbudget import model as M, ctrain as CT
from beliefbudget.process import Factor, Process, kl


def to_tree(mod, flat):
    s = mod.split(flat); t = {"E": s["E"], "bU": s["bU"], "blocks": []}
    for k in ("P", "gf", "of", "D1", "e1", "D2", "U"):
        if k in s: t[k] = s[k]
    for l in range(mod.L):
        b = {}
        for k in ("Q", "K", "O", "R", "W1", "b1", "W2", "b2", "rel", "g1", "o1", "g2", "o2"):
            if f"{k}{l}" in s: b[k] = s[f"{k}{l}"]
        t["blocks"].append(b)
    return jax.tree.map(jnp.asarray, t)


@pytest.mark.parametrize("kw", [dict(), dict(d=1), dict(abspos=True), dict(ln=True), dict(channel=True), dict(L=3, d=5), dict(rk=1), dict(rk=2, d=5)])
def test_gradient_matches_jax(kw):
    jax.config.update("jax_enable_x64", False)
    mod = CT.Model(**{**dict(V=12, d=3, L=2, H=3, dh=4, m=24, T=10, decm=20), **kw})
    mc = M.ModelCfg(V=12, d=mod.d, L=mod.L, H=3, dh=4, m=24, T=10, pos="abs" if mod.abspos else "rel",
                    norm="ln" if mod.ln else "none", channel=mod.channel, dec_m=20)
    flat = mod.init(3); rng = np.random.default_rng(0)
    tok = rng.integers(0, 12, (32, 10)).astype(np.int32)
    tin = np.concatenate([np.full((32, 1), 12, np.int32), tok[:, :-1]], 1)
    noise = rng.standard_normal((32, 10, mod.d)).astype(np.float32) if mod.channel else None
    snr = 7.0

    def loss(fl):
        s = to_tree_j(mod, fl)
        if mod.channel:
            z = M.channel_encode(s, tin, mc, snr) + noise
            lg = M.decode(s, z, mc)
        elif mod.rk:
            lg = M.encode(s, tin, mc) @ s["A"] @ s["U"] + s["bU"]
        else:
            lg = M.logits(s, tin, mc)
        return optax.softmax_cross_entropy_with_integer_labels(lg, tok).mean()

    def to_tree_j(mod, fl):
        out, i = {}, 0
        for name, sh in mod.shapes():
            k = int(np.prod(sh)); out[name] = fl[i:i + k].reshape(sh); i += k
        t = {k: out[k] for k in ("E", "bU", "P", "gf", "of", "D1", "e1", "D2", "U", "A") if k in out}
        t["blocks"] = [{k: out[f"{k}{l}"] for k in ("Q", "K", "O", "R", "W1", "b1", "W2", "b2", "rel", "g1", "o1", "g2", "o2") if f"{k}{l}" in out}
                       for l in range(mod.L)]
        return t

    lj, gj = jax.value_and_grad(loss)(jnp.asarray(flat))
    lc, gc = CT.loss_grad(mod, flat, tin, tok, noise, snr)
    assert abs(lc - float(lj)) < 2e-5
    gj = np.asarray(gj)
    np.testing.assert_allclose(gc, gj, atol=3e-5 * max(1, np.abs(gj).max()), rtol=2e-3)
    if not mod.channel and not mod.rk:
        pj = np.asarray(jax.nn.softmax(M.logits(to_tree(mod, flat), tin, mc), -1))
        np.testing.assert_allclose(CT.forward(mod, flat, tin)["probs"], pj, atol=1e-5)


def test_c_sampler_follows_the_process():
    """Tokens drawn in C must be scored by the exact filter at exactly its own entropy, per factor."""
    proc = Process((Factor(2, .1, .15), Factor(3, .2, .3, True), Factor(4, .05, .4)))
    T, nb = 20, 1500
    rs = np.random.SeedSequence(5).generate_state(4, np.uint64)
    ti = np.empty((nb, T, 16), np.int32); tg = np.empty((nb, T, 16), np.int32)
    CT.lib.sample_tokens(rs.ctypes.data_as(CT.up), 3, CT.I(np.array(proc.ns, np.int32)), CT.I(np.array([0, 1, 0], np.int32)),
                         CT.F(np.array([.1, .2, .05], np.float32)), CT.F(np.array([.15, .3, .4], np.float32)), proc.V, T, nb, CT.I(ti), CT.I(tg))
    tok = CT._unblocks(tg); dg = proc.digits()
    assert (CT._unblocks(ti)[:, 1:] == tok[:, :-1]).all() and (CT._unblocks(ti)[:, 0] == proc.V).all()
    xs = [dg[tok, k] for k in range(3)]
    _, ps = proc.filter(xs)
    for p, x in zip(ps, xs):
        hit = np.take_along_axis(p, x[..., None], -1)[..., 0]
        ent = -(p * np.log(p)).sum(-1).mean()
        assert abs(-np.log(hit).mean() - ent) < 0.004
        n = p.shape[-1]
        assert abs(np.bincount(x.ravel(), minlength=n) / x.size - 1 / n).max() < 0.005


def test_exact_model_scores_one():
    proc = Process((Factor(2, .1, .15), Factor(3, .2, .3)))
    ev = CT.Evaluator(proc, 16, 64)
    s = ev.score(ev.joint)
    assert abs(s["frac"] - 1) < 1e-9 and np.allclose(s["retention"], 1)
    s = ev.score(np.full_like(ev.joint, 1 / proc.V))
    assert abs(s["frac"]) < 1e-9 and np.allclose(s["retention"], 0, atol=1e-9)


def test_position_only_attention():
    """noqk must equal the ordinary model with its query projections set to zero, and never move Q or K."""
    kw = dict(V=12, d=3, L=2, H=3, dh=4, m=24, T=10); a, b = CT.Model(**kw), CT.Model(**kw, noqk=True)
    flat = a.init(3); rng = np.random.default_rng(1); tok = rng.integers(0, 12, (32, 10)).astype(np.int32)
    tin = np.concatenate([np.full((32, 1), 12, np.int32), tok[:, :-1]], 1)
    zero = flat.copy(); parts = a.split(zero)
    for l in range(2): parts[f"Q{l}"][:] = 0
    la, ga = CT.loss_grad(a, zero, tin, tok); lb, gb = CT.loss_grad(b, flat, tin, tok)
    assert abs(la - lb) < 1e-6
    A, B = a.split(ga), b.split(gb)
    for k in A:
        if k[0] in "QK": assert np.abs(B[k]).max() == 0
        else: np.testing.assert_allclose(A[k], B[k], atol=1e-6)

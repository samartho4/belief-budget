"""Python side of ctrain.c: parameters, training loop, exact evaluation."""
from __future__ import annotations
import ctypes as C
import os
import subprocess
import time
from dataclasses import dataclass, asdict, replace
import numpy as np
from .process import Process, Factor, kl

_here = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(_here, "libctrain.so")
_src = os.path.join(_here, "ctrain.c")
W = 16


def _build():
    if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(_src):
        tmp = _so + f".{os.getpid()}"
        subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-mno-recip", "-shared", "-fPIC", _src, "-o", tmp, "-lm"])
        os.replace(tmp, _so)
    lib = C.CDLL(_so)
    lib.loss_grad.restype = C.c_float
    lib.forward.restype = C.c_float
    lib.n_params.restype = C.c_int
    return lib


lib = _build()
fp, ip, up = C.POINTER(C.c_float), C.POINTER(C.c_int32), C.POINTER(C.c_uint64)
F = lambda a: a.ctypes.data_as(fp) if a is not None else None
I = lambda a: a.ctypes.data_as(ip) if a is not None else None


@dataclass(frozen=True)
class Model:
    """Transformer shape. Only `d` (residual width) and `L` (layers) are varied in the main runs."""
    V: int
    d: int
    L: int = 2
    H: int = 4
    dh: int = 4
    m: int = 64
    T: int = 32
    abspos: bool = False
    ln: bool = False
    channel: bool = False
    decm: int = 128
    rk: int = 0                 # if > 0, the read-out sees only rk linear combinations of the stream
    noqk: bool = False          # attention weights depend on position only

    def ints(self):
        return np.array([self.V, self.d, self.L, self.H, self.dh, self.m, self.T, self.abspos, self.ln,
                         self.channel, self.decm, self.rk, self.noqk], np.int32)

    def shapes(self):
        c = self; out = [("E", (c.V + 1, c.d))]
        if c.abspos: out.append(("P", (c.T, c.d)))
        for l in range(c.L):
            out += [(f"Q{l}", (c.H, c.d, c.dh)), (f"K{l}", (c.H, c.d, c.dh)), (f"O{l}", (c.H, c.d, c.dh)),
                    (f"R{l}", (c.H, c.dh, c.d)), (f"W1{l}", (c.d, c.m)), (f"b1{l}", (c.m,)),
                    (f"W2{l}", (c.m, c.d)), (f"b2{l}", (c.d,))]
            if not c.abspos: out.append((f"rel{l}", (c.H, c.T)))
            if c.ln: out += [(f"g1{l}", (c.d,)), (f"o1{l}", (c.d,)), (f"g2{l}", (c.d,)), (f"o2{l}", (c.d,))]
        if c.ln: out += [("gf", (c.d,)), ("of", (c.d,))]
        if c.channel: out += [("D1", (c.d, c.decm)), ("e1", (c.decm,)), ("D2", (c.decm, c.V))]
        if c.rk: out.append(("A", (c.d, c.rk)))
        if not c.channel: out.append(("U", (c.rk or c.d, c.V)))
        out.append(("bU", (c.V,)))
        return out

    def split(self, flat):
        out, i = {}, 0
        for name, sh in self.shapes():
            k = int(np.prod(sh)); out[name] = flat[i:i + k].reshape(sh); i += k
        assert i == flat.size
        return out

    def init(self, seed: int):
        rng = np.random.default_rng(seed); c = self
        std = dict(E=0.3, P=0.3, Q=c.d ** -.5, K=c.d ** -.5, O=c.d ** -.5, R=0.5 / (c.dh * c.H) ** .5,
                   W1=c.d ** -.5, b1=0.5, W2=0.5 / c.m ** .5, b2=0.0, D1=c.d ** -.5, e1=0.5,
                   D2=0.5 / c.decm ** .5, A=c.d ** -.5, U=0.3 / (c.rk or c.d) ** .5, bU=0.0, o1=0.0, o2=0.0, of=0.0)
        parts = []
        for name, sh in self.shapes():
            key = name.rstrip("0123456789") if name[:2] not in ("W1", "W2", "b1", "b2", "g1", "g2", "o1", "o2", "D1", "D2", "e1") else name[:2]
            if key in ("g1", "g2", "gf"):
                a = np.ones(sh)
            elif key == "rel":   # heads start with different recency slopes
                a = -np.linspace(0, 1, c.H)[:, None] * np.arange(c.T)[None] + 0.1 * rng.standard_normal(sh)
            else:
                a = std[key] * rng.standard_normal(sh)
            parts.append(a.ravel())
        flat = np.concatenate(parts).astype(np.float32)
        assert flat.size == lib.n_params(I(self.ints()))
        return flat


@dataclass(frozen=True)
class Opt:
    steps: int = 5000
    B: int = 64
    lr: float = 5e-3
    lr_end: float = 0.02
    warmup: int = 100
    clip: float = 1.0


def _blocks(tok):
    """(B,T) -> (B/16, T, 16)"""
    B, T = tok.shape
    return np.ascontiguousarray(tok.reshape(B // W, W, T).transpose(0, 2, 1).astype(np.int32))


def _unblocks(a):
    """(nb, T, 16, ...) -> (B, T, ...)"""
    nb, T = a.shape[:2]
    return a.swapaxes(1, 2).reshape(nb * W, T, *a.shape[3:])


def loss_grad(mod, flat, tok_in, tgt, noise=None, snr=1.0):
    g = np.zeros_like(flat)
    nz = None
    if noise is not None:   # (B,T,d) -> (nb,T,d,16)
        B, T, d = noise.shape
        nz = np.ascontiguousarray(noise.reshape(B // W, W, T, d).transpose(0, 2, 3, 1).astype(np.float32))
    l = lib.loss_grad(I(mod.ints()), F(flat), tok_in.shape[0] // W, I(_blocks(tok_in)), I(_blocks(tgt)), F(nz), C.c_float(snr), F(g))
    return l, g


def forward(mod, flat, tok_in, noise_seed=None, gain=1.0, want_res=False, want_probs=True, want_chan=False):
    B, T = tok_in.shape; nb = B // W
    nz = None
    if mod.channel and noise_seed is not None:
        nz = np.random.default_rng(noise_seed).standard_normal((nb, T, mod.d, W), np.float32)
    pr = np.empty((nb, T, W, mod.V), np.float32) if want_probs else None
    S = 2 * mod.L + 1
    rs = np.empty((nb, S, T, W, mod.d), np.float32) if want_res else None
    ch = np.empty((nb, T, W, mod.d), np.float32) if want_chan else None
    pw = lib.forward(I(mod.ints()), F(flat), nb, I(_blocks(tok_in)), F(nz), C.c_float(gain), F(pr), F(rs), F(ch))
    out = dict(power=float(pw))
    if want_probs: out["probs"] = _unblocks(pr)
    if want_res: out["res"] = np.stack([_unblocks(rs[:, s]) for s in range(S)], 0)   # (S,B,T,d)
    if want_chan: out["chan"] = _unblocks(ch)
    return out


class Trainer:
    """One model being trained on one process (or on supplied token rows)."""

    def __init__(self, mod: Model, opt: Opt, proc: Process = None, seed: int = 0, snr: float = 1.0, data=None):
        self.mod, self.opt, self.proc, self.seed, self.snr = mod, opt, proc, seed, snr
        self.p = mod.init(10_000 + seed)
        self.m1, self.m2 = np.zeros_like(self.p), np.zeros_like(self.p)
        self.rs = np.random.SeedSequence([seed, 987]).generate_state(4, np.uint64)
        self.step = 0; self.losses = []
        if proc is not None:
            self.ns = np.array(proc.ns, np.int32); self.hard = np.array([f.hard for f in proc.factors], np.int32)
            self.eps = np.array([f.eps for f in proc.factors], np.float32); self.u = np.array([f.u for f in proc.factors], np.float32)
            assert proc.V == mod.V
        self.data = None if data is None else np.ascontiguousarray(data.astype(np.int32))

    def run(self, n):
        n = min(n, self.opt.steps - self.step)
        if n <= 0: return self
        o = self.opt; l = np.zeros(n, np.float32)
        K = 0 if self.proc is None else len(self.ns)
        lib.train_chunk(I(self.mod.ints()), o.B // W, C.c_float(o.lr), C.c_float(o.lr_end), o.warmup, o.steps, C.c_float(o.clip),
                        C.c_float(self.snr), K, I(self.ns) if K else None, I(self.hard) if K else None,
                        F(self.eps) if K else None, F(self.u) if K else None,
                        I(self.data), C.c_int64(0 if self.data is None else len(self.data)),
                        F(self.p), F(self.m1), F(self.m2), self.rs.ctypes.data_as(up), self.step, n, F(l))
        self.step += n; self.losses.append(l)
        if not np.isfinite(l).all():
            raise FloatingPointError("training diverged")
        return self


class Evaluator:
    """Exact comparison with the Bayes-optimal predictor on a fixed set of contexts."""

    def __init__(self, proc: Process, T: int = 32, B: int = 1024, seed: int = 12345):
        d = proc.sample(B, T, seed)
        self.proc, self.T, self.B = proc, T, B
        self.xs, self.tok = d["xs"], d["tokens"].astype(np.int32)
        self.etas, self.ps = proc.filter(d["xs"])
        self.values = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in self.ps])
        self.joint = proc.joint(self.ps)
        self.tok_in = np.concatenate([np.full((B, 1), proc.V, np.int32), self.tok[:, :-1]], 1)

    def marginals(self, q):
        qq = q.reshape(q.shape[:-1] + self.proc.ns); K = self.proc.K; lead = q.ndim - 1
        return [qq.sum(axis=tuple(lead + j for j in range(K) if j != k)) for k in range(K)]

    def score(self, q):
        q = np.asarray(q, np.float64); q = q / q.sum(-1, keepdims=True)
        excess = kl(self.joint, q).mean()
        klk = np.array([kl(p, r).mean() for p, r in zip(self.ps, self.marginals(q))])
        return dict(frac=float(1 - excess / self.values.sum()), excess=float(excess),
                    retention=(1 - klk / self.values).tolist(), cross=float(excess - klk.sum()))

    def model(self, tr: Trainer, draws: int = 4):
        if not tr.mod.channel:
            return self.score(forward(tr.mod, tr.p, self.tok_in)["probs"])
        pw = forward(tr.mod, tr.p, self.tok_in, want_probs=False)["power"]
        gain = (tr.snr / (pw + 1e-9)) ** .5
        rs = [self.score(forward(tr.mod, tr.p, self.tok_in, noise_seed=j, gain=gain)["probs"]) for j in range(draws)]
        return {k: np.mean([r[k] for r in rs], 0).tolist() for k in rs[0]}


def train(proc, mod, opt=Opt(), seed=0, snr=1.0, evals=(), evaluator=None):
    """Train one model; returns (trainer, list of scores at the requested steps and at the end)."""
    ev = evaluator or Evaluator(proc, mod.T)
    tr = Trainer(mod, opt, proc, seed, snr); hist = []
    for s in sorted(set([e for e in evals if e < opt.steps] + [opt.steps])):
        tr.run(s - tr.step)
        hist.append(dict(step=s, **ev.model(tr)))
    return tr, hist

"""Q2 of the brief: a process whose belief state should not sit in the residual stream.

Blocks of: n fair bits (one token each), a query q uniform on 1..n, the answer bit b_q.
After the last write the Bayesian belief is a point mass on one of 2^n register contents.
Question: is that belief (or even its n separate marginals) linearly readable at that position from the
residual stream, all layers concatenated?
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from beliefbudget import ctrain as CT


def sample(N, n, blocks, rng):
    V = n + 2; rows = [np.full((N, 1), V)]; bits = []
    for _ in range(blocks):
        b = rng.integers(0, 2, (N, n)); q = rng.integers(0, n, (N, 1))
        rows += [b, 2 + q, np.take_along_axis(b, q, 1)]; bits.append((b, q[:, 0]))
    return np.concatenate(rows, 1).astype(np.int32), bits


def r2(X, Y, Xt, Yt, ridge=1e-3):
    mu, my = X.mean(0), Y.mean(0); s = X.std(0) + 1e-6
    A = (X - mu) / s; W = np.linalg.solve(A.T @ A + ridge * len(A) * np.eye(A.shape[1]), A.T @ (Y - my))
    P = (Xt - mu) / s @ W + my
    return 1 - ((Yt - P) ** 2).mean(0) / ((Yt - Yt.mean(0)) ** 2).mean(0)


def probe(mod, flat, n, blocks, seed=9, N=24000):
    tok, bits = sample(N, n, blocks, np.random.default_rng(seed)); tin = tok[:, :-1]
    last = (blocks - 1) * (n + 2) + n          # input index holding the last written bit of the last block (BOS at 0)
    X = {}
    for part in np.array_split(np.arange(N), 24):
        part = part[: len(part) // 16 * 16]
        res = CT.forward(mod, flat, tin[part], want_res=True, want_probs=False)["res"]      # (S,b,T,d)
        for nm, pos in (("last_write", last), ("query", last + 1)):
            X.setdefault(nm, []).append(np.concatenate(list(res[:, :, pos]), -1))
        X.setdefault("idx", []).append(part)
    idx = np.concatenate(X["idx"]); b, q = bits[-1]; Y = 2.0 * b[idx] - 1; ntr = int(0.7 * len(idx))
    A = np.concatenate(X["last_write"]).astype(np.float64); Q = np.concatenate(X["query"]).astype(np.float64)
    ans = 2.0 * np.take_along_axis(b, q[:, None], 1)[idx] - 1
    return dict(bits_at_last_write=r2(A[:ntr], Y[:ntr], A[ntr:], Y[ntr:])[::-1].tolist(),     # index = age in tokens
                bits_at_query=r2(Q[:ntr], Y[:ntr], Q[ntr:], Y[ntr:])[::-1].tolist(),
                asked_bit_at_query=float(r2(Q[:ntr], ans[:ntr], Q[ntr:], ans[ntr:])[0]), stream_numbers=A.shape[1])


def loss_and_accuracy(mod, flat, n, blocks, seed=10, N=8192):
    tok, _ = sample(N, n, blocks, np.random.default_rng(seed)); T = tok.shape[1] - 1; nll = np.zeros(T); acc = []
    for part in np.split(np.arange(N), 8):
        pr = CT.forward(mod, flat, tok[part, :-1])["probs"]; tg = tok[part, 1:]
        nll += -np.log(np.take_along_axis(pr, tg[..., None], -1)[..., 0] + 1e-30).mean(0) / 8
        a = np.arange(blocks) * (n + 2) + n + 1; acc.append((pr[:, a].argmax(-1) == tg[:, a]).mean())
    opt = blocks * (n * np.log(2) + np.log(n)) / T
    return dict(loss=float(nll.mean()), optimal=float(opt), gap_pct=float(100 * (nll.mean() / opt - 1)), answer_accuracy=float(np.mean(acc)))


def main(n, seed, steps, blocks=3, d=64):
    T = blocks * (n + 2); mod = CT.Model(V=n + 2, d=d, L=2, H=4, dh=16, m=256, T=T, abspos=True, ln=True)
    rng = np.random.default_rng(100 + seed); t0 = time.time()
    tr = CT.Trainer(mod, CT.Opt(steps=steps, B=64, lr=2e-3), None, seed, data=sample(100_000, n, blocks, rng)[0])
    before = probe(mod, tr.p, n, blocks); log = []
    while tr.step < steps:
        tr.run(1000); tr.data = np.ascontiguousarray(sample(100_000, n, blocks, rng)[0])
        log.append(dict(step=tr.step, **loss_and_accuracy(mod, tr.p, n, blocks))); print(n, seed, log[-1], round(time.time() - t0), "s", flush=True)
    return dict(n=n, seed=seed, d=d, trained=probe(mod, tr.p, n, blocks), untrained=before, log=log)


if __name__ == "__main__":
    n, seed, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    blocks = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    r = main(n, seed, steps, blocks)
    json.dump(dict(r, blocks=blocks), open(os.path.join(spec.RES, f"register_n{n}_s{seed}.json"), "w"))
    print({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in r["trained"].items()})

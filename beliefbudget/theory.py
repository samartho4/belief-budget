"""What an ideal predictor would keep under each kind of scarcity.

Nothing here is fitted to a transformer. Inputs are the exact Bayesian predictions of the process.

* `rank_optimum`     scarce DIMENSIONS: the best predictor whose logits are linear in d numbers.
* `ib_curve`,
  `rate_allocation`  scarce BITS: information-bottleneck (predictive rate-distortion) curves per
                     factor and the optimal split of a bit budget between independent factors.
* `fixed_code_fit`   best linear-softmax read-out for a representation someone else chose
                     (used for the "largest belief variance" and "fastest first" rivals).
"""
from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import minimize
from .process import Process, kl


# ------------------------------------------------------------------ scarce dimensions
def _nll(Z, U, b, P):
    lg = Z @ U.T + b
    lg -= lg.max(1, keepdims=True)
    q = np.exp(lg); q /= q.sum(1, keepdims=True)
    return -(P * np.log(q + 1e-300)).sum() / len(P), (q - P) / len(P), q


def rank_optimum_from(P, U0, Z0, b0, maxiter=400, ridge=1e-7):
    """L-BFGS on (U, b, Z): minimise mean KL(P_h || softmax(U z_h + b)); z_h is free per context."""
    N, V = P.shape; d = U0.shape[1]
    H = -(np.where(P > 0, P * np.log(np.maximum(P, 1e-300)), 0)).sum() / N
    sz = np.sqrt(N)      # precondition: per-context variables see gradients 1/N as large

    def f(x):
        U = x[:V * d].reshape(V, d); b = x[V * d:V * d + V]; Z = x[V * d + V:].reshape(N, d) * sz
        l, e, _ = _nll(Z, U, b, P)
        gU = e.T @ Z + 2 * ridge * U; gb = e.sum(0); gZ = e @ U + 2 * ridge * Z / N
        return l - H + ridge * (U ** 2).sum() + ridge * (Z ** 2).sum() / N, np.concatenate([gU.ravel(), gb, gZ.ravel() * sz])

    x0 = np.concatenate([U0.ravel(), b0, (Z0 / sz).ravel()])
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-9))
    U = r.x[:V * d].reshape(V, d); b = r.x[V * d:V * d + V]; Z = r.x[V * d + V:].reshape(N, d) * sz
    l, _, q = _nll(Z, U, b, P)
    return dict(kl=l - H, U=U, b=b, Z=Z, q=q)


def allocations(dims, d):
    """All ways to give each factor 0..dims_k dimensions with total d."""
    return [a for a in itertools.product(*[range(D + 1) for D in dims]) if sum(a) == min(d, sum(dims))]


def _structured_start(proc: Process, ps, alloc, d, rng):
    """Read-out built from factor contrasts: alloc[k] random orthogonal directions of factor k."""
    dg = proc.digits(); N = len(ps[0]); U = np.zeros((proc.V, d)); Z = np.zeros((N, d)); j = 0
    for k, (f, a) in enumerate(zip(proc.factors, alloc)):
        lp = np.log(ps[k]); lp = lp - lp.mean(1, keepdims=True)
        G = rng.standard_normal((f.n, a)); G -= G.mean(0)
        if a:
            Q, _ = np.linalg.qr(G)
            U[:, j:j + a] = Q[dg[:, k]]; Z[:, j:j + a] = lp @ Q; j += a
    if j < d:
        U[:, j:] = 1e-2 * rng.standard_normal((proc.V, d - j)); Z[:, j:] = 1e-2 * rng.standard_normal((N, d - j))
    return U, Z, np.zeros(proc.V)


def rank_optimum(proc: Process, ps, d, n_random=3, n_struct=6, seed=0, maxiter=400, n_search=3000, polish=True):
    """Best d-number read-out for the product process. ps: list of (N, n_k) exact predictions."""
    rng = np.random.default_rng(seed)
    P = proc.joint([p[None] for p in ps])[0]; N = len(P)
    vals = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in ps])
    if d >= proc.D:
        return dict(kl=0.0, frac=1.0, retention=[1.0] * proc.K, alloc=[f.dims for f in proc.factors], alternatives=[])
    per = vals / np.array([f.dims for f in proc.factors])
    al = sorted(allocations([f.dims for f in proc.factors], d), key=lambda a: -np.dot(a, per))[:n_struct]
    sub = rng.choice(N, min(n_search, N), replace=False)
    runs = []
    for a in al:
        U, Z, b = _structured_start(proc, [p[sub] for p in ps], a, d, rng)
        runs.append((a, rank_optimum_from(P[sub], U, Z, b, maxiter)))
    for _ in range(n_random):
        runs.append((None, rank_optimum_from(P[sub], 0.3 * rng.standard_normal((proc.V, d)), 0.3 * rng.standard_normal((len(sub), d)), np.zeros(proc.V), maxiter)))
    runs.sort(key=lambda r: r[1]["kl"])

    def describe(sol, idx):
        q = sol["q"].reshape((-1,) + proc.ns); out = []
        for k in range(proc.K):
            qk = q.sum(axis=tuple(j + 1 for j in range(proc.K) if j != k))
            out.append(1 - kl(ps[k][idx], qk).mean() / kl(ps[k][idx], np.full(proc.ns[k], 1 / proc.ns[k])).mean())
        return out

    best = runs[0][1]; idx = sub
    alts = [dict(alloc=a, kl=float(r["kl"]), retention=np.round(describe(r, sub), 4).tolist()) for a, r in runs]
    if polish and N > len(sub):
        # extend to every context: first fit z for fixed read-out, then polish everything jointly
        Z = np.zeros((N, d)); Z[sub] = best["Z"]
        C = np.linalg.lstsq(np.c_[np.log(P[sub] + 1e-300), np.ones(len(sub))], best["Z"], rcond=None)[0]
        rest = np.setdiff1d(np.arange(N), sub); Z[rest] = np.c_[np.log(P[rest] + 1e-300), np.ones(len(rest))] @ C
        best = rank_optimum_from(P, best["U"], Z, best["b"], maxiter); idx = np.arange(N)
    return dict(kl=float(best["kl"]), frac=float(1 - best["kl"] / vals.sum()), retention=[float(x) for x in describe(best, idx)],
                alloc=runs[0][0], alternatives=alts, U=best["U"], b=best["b"], Z=best["Z"])


def logit_coords(ps):
    """Exact read-out coordinates: centred log-probabilities of every factor, (N, sum n_k)."""
    out = []
    for p in ps:
        lp = np.log(np.maximum(p, 1e-300)); out.append(lp - lp.mean(1, keepdims=True))
    return np.concatenate(out, 1)


def linear_optimum(proc: Process, ps, d, n_random=3, n_struct=6, seed=0, maxiter=600, n_search=3000):
    """Best predictor whose d numbers are a LINEAR function of the exact read-out coordinates.

    Same read-out as `rank_optimum`, but the code is z = X A with X the per-factor log-odds, i.e. a
    linear image of the belief geometry. The gap between the two optima is what a context-dependent
    (non-linear) packing of beliefs would buy.

    All starts are run on `n_search` contexts; the best two are then polished on every context.
    """
    rng = np.random.default_rng(seed)
    if len(ps[0]) > 1.5 * n_search and d < proc.D:
        sub = rng.choice(len(ps[0]), n_search, replace=False)
        rough = linear_optimum(proc, [p[sub] for p in ps], d, n_random, n_struct, seed, maxiter, n_search)
        return linear_optimum_polish(proc, ps, rough, maxiter=400)
    P = proc.joint([p[None] for p in ps])[0]; N, V = P.shape
    X = logit_coords(ps); D = X.shape[1]
    vals = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in ps])
    if d >= proc.D:
        return dict(kl=0.0, frac=1.0, retention=[1.0] * proc.K, alternatives=[])
    H = -(np.where(P > 0, P * np.log(np.maximum(P, 1e-300)), 0)).sum() / N
    dg = proc.digits(); off = np.concatenate([[0], np.cumsum(proc.ns)])

    def f(x):
        A = x[:D * d].reshape(D, d); U = x[D * d:D * d + V * d].reshape(V, d); b = x[D * d + V * d:]
        Z = X @ A
        l, e, _ = _nll(Z, U, b, P)
        return l - H, np.concatenate([(X.T @ (e @ U)).ravel(), (e.T @ Z).ravel(), e.sum(0)])

    per = vals / np.array([q.dims for q in proc.factors])
    al = sorted(allocations([q.dims for q in proc.factors], d), key=lambda a: -np.dot(a, per))[:n_struct]
    starts = []
    for a in al:
        A = np.zeros((D, d)); U = np.zeros((V, d)); j = 0
        for k, ak in enumerate(a):
            if ak:
                G = rng.standard_normal((proc.ns[k], ak)); G -= G.mean(0); Q, _ = np.linalg.qr(G)
                A[off[k]:off[k + 1], j:j + ak] = Q; U[:, j:j + ak] = Q[dg[:, k]]; j += ak
        starts.append((a, A + 1e-3 * rng.standard_normal(A.shape), U + 1e-3 * rng.standard_normal(U.shape)))
    starts += [(None, 0.3 * rng.standard_normal((D, d)), 0.3 * rng.standard_normal((V, d))) for _ in range(n_random)]
    sols = []
    for a, A, U in starts:
        r = minimize(f, np.concatenate([A.ravel(), U.ravel(), np.zeros(V)]), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxcor=20, ftol=1e-13, gtol=1e-10))
        A = r.x[:D * d].reshape(D, d); U = r.x[D * d:D * d + V * d].reshape(V, d); b = r.x[D * d + V * d:]
        l, _, q = _nll(X @ A, U, b, P); q = q.reshape((-1,) + proc.ns); ret = []
        for k in range(proc.K):
            qk = q.sum(axis=tuple(j + 1 for j in range(proc.K) if j != k))
            ret.append(float(1 - kl(ps[k], qk).mean() / vals[k]))
        sols.append(dict(start=a, kl=float(l - H), retention=ret, A=A, U=U, b=b))
    sols.sort(key=lambda s: s["kl"]); best = sols[0]
    second = next((s for s in sols if np.abs(np.array(s["retention"]) - best["retention"]).max() > 0.02), None)
    return dict(kl=best["kl"], frac=float(1 - best["kl"] / vals.sum()), retention=best["retention"], A=best["A"], U=best["U"], b=best["b"],
                second=second, alternatives=[dict(start=s["start"], kl=s["kl"], retention=np.round(s["retention"], 4).tolist()) for s in sols])


def linear_optimum_polish(proc, ps, rough, maxiter=400):
    """Refit (A, U, b) on all contexts, starting from solutions found on a subset."""
    P = proc.joint([p[None] for p in ps])[0]; N, V = P.shape; X = logit_coords(ps); D = X.shape[1]
    vals = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in ps])
    H = -(np.where(P > 0, P * np.log(np.maximum(P, 1e-300)), 0)).sum() / N; sols = []
    for s in [rough] + ([rough["second"]] if rough.get("second") else []):
        d = s["A"].shape[1]

        def f(x):
            A = x[:D * d].reshape(D, d); U = x[D * d:D * d + V * d].reshape(V, d); b = x[D * d + V * d:]
            Z = X @ A; l, e, _ = _nll(Z, U, b, P)
            return l - H, np.concatenate([(X.T @ (e @ U)).ravel(), (e.T @ Z).ravel(), e.sum(0)])
        r = minimize(f, np.concatenate([s["A"].ravel(), s["U"].ravel(), s["b"]]), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-9))
        A = r.x[:D * d].reshape(D, d); U = r.x[D * d:D * d + V * d].reshape(V, d); b = r.x[D * d + V * d:]
        l, _, q = _nll(X @ A, U, b, P); q = q.reshape((-1,) + proc.ns)
        ret = [float(1 - kl(ps[k], q.sum(axis=tuple(j + 1 for j in range(proc.K) if j != k))).mean() / vals[k]) for k in range(proc.K)]
        sols.append(dict(kl=float(l - H), retention=ret, A=A, U=U, b=b))
    best = min(sols, key=lambda s: s["kl"])
    return dict(best, frac=float(1 - best["kl"] / vals.sum()), alternatives=rough["alternatives"])


def fixed_code_fit(proc: Process, ps, Z, maxiter=500):
    """Best linear-softmax read-out for given codes Z (N,d). Convex."""
    P = proc.joint([p[None] for p in ps])[0]; N, V = P.shape; d = Z.shape[1]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    H = -(np.where(P > 0, P * np.log(np.maximum(P, 1e-300)), 0)).sum() / N

    def f(x):
        U = x[:V * d].reshape(V, d); b = x[V * d:]
        l, e, _ = _nll(Z, U, b, P)
        return l - H, np.concatenate([(e.T @ Z).ravel(), e.sum(0)])
    r = minimize(f, np.zeros(V * d + V), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
    U = r.x[:V * d].reshape(V, d); b = r.x[V * d:]
    l, _, q = _nll(Z, U, b, P); q = q.reshape((-1,) + proc.ns); ret = []
    for k in range(proc.K):
        qk = q.sum(axis=tuple(j + 1 for j in range(proc.K) if j != k))
        ret.append(float(1 - kl(ps[k], qk).mean() / kl(ps[k], np.full(proc.ns[k], 1 / proc.ns[k])).mean()))
    vals = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in ps])
    return dict(kl=float(l - H), frac=float(1 - (l - H) / vals.sum()), retention=ret)


# ------------------------------------------------------------------ scarce bits
def ib_curve(p, M=48, N=800, betas=None, iters=150, seed=0):
    """Information-bottleneck curve of one factor.

    p: (N,n) exact next-symbol distributions, one per context (contexts equally likely).
    Returns (rate, value) in nats: value = I(code; next symbol), rate = I(code; context),
    as the upper concave envelope over an annealed sweep started from both ends.
    """
    rng = np.random.default_rng(seed)
    P = p[rng.choice(len(p), min(N, len(p)), replace=False)]
    N, n = P.shape; pbar = P.mean(0); LP = np.log(P + 1e-300); H = (P * LP).sum(1)
    betas = np.geomspace(400, 1.02, 34) if betas is None else np.asarray(betas)
    pts = [(0.0, 0.0)]

    def sweep(bs, Q, w):
        for be in bs:
            for it in range(iters):
                D = H[:, None] - P @ np.log(Q + 1e-300).T                     # KL(p_h || q_z)
                lw = np.log(w + 1e-300) - be * D
                lw -= lw.max(1, keepdims=True); R = np.exp(lw); R /= R.sum(1, keepdims=True)
                w2 = R.mean(0); Q2 = (R.T @ P) / (N * w2[:, None] + 1e-300)
                dead = w2 < 1e-12; Q2[dead] = pbar
                ch = np.abs(w2 - w).sum(); w, Q = w2, Q2
                if ch < 1e-7: break
            rate = (R * (np.log(R + 1e-300) - np.log(w + 1e-300))).sum(1).mean()
            val = (w * kl(np.maximum(Q, 1e-300), pbar)).sum()
            if rate > 2e-3:                 # below this both numbers are round-off
                pts.append((float(rate), float(val)))
    Q0 = P[rng.choice(N, M, replace=N < M)]
    sweep(betas, Q0.copy(), np.full(M, 1 / M))
    sweep(betas[::-1], 0.9 * pbar + 0.1 * Q0, np.full(M, 1 / M))
    vmax = kl(P, pbar).mean()
    pts.append((np.log(len(P)), float(vmax)))
    return concave_envelope(np.array(pts))


def concave_envelope(pts):
    pts = pts[np.lexsort((-pts[:, 1], pts[:, 0]))]; hull = []
    for x, y in pts:
        if hull and y <= hull[-1][1]: continue
        while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (x - hull[-2][0]) <= (y - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append((x, y))
    return np.array(hull)


def rate_allocation(curves, rate=None, total_value=None):
    """Best split of a bit budget over independent factors (greedy on concave curves).

    Give either the total `rate` or the `total_value` to be reached (both in nats).
    """
    segs = []
    for k, c in enumerate(curves):
        dr, dv = np.diff(c[:, 0]), np.diff(c[:, 1])
        segs += [(dv[i] / max(dr[i], 1e-12), k, dr[i], dv[i]) for i in range(len(dr))]
    segs.sort(key=lambda s: -s[0])
    R = np.zeros(len(curves)); Vv = np.zeros(len(curves))
    for sl, k, dr, dv in segs:
        t = 1.0
        if rate is not None: t = min(t, (rate - R.sum()) / dr)
        if total_value is not None: t = min(t, (total_value - Vv.sum()) / dv)
        t = max(t, 0.0); R[k] += t * dr; Vv[k] += t * dv
        if t < 1: break
    return dict(rate=R, value=Vv, total_rate=float(R.sum()))


# ------------------------------------------------------------------ one filter per direction
def filter_decay(f):
    """Per-step decay of the optimal linear filter for a switching factor (steady-state Kalman).

    s has autocorrelation a^|lag|; one observation carries it with gain kappa and noise 1-kappa^2.
    Returns theta in [0,1): evidence j steps old is weighted theta^j. Memory length = -1/ln(theta).
    """
    a, k = f.a, f.kappa
    if k >= 1 - 1e-9:
        return 0.0
    R = (1 - k * k) / (k * k); P = 1.0
    for _ in range(10000):
        P2 = a * a * P * R / (P + R) + 1 - a * a
        if abs(P2 - P) < 1e-14: break
        P = P2
    return a * (1 - P / (P + R))


def one_filter_optimum(proc: Process, tok, ps, seed=0, n_random=4, hidden=24, maxiter=1500):
    """Best predictor for a residual stream of width ONE.

    Attention can only filter a direction, not the beliefs inside it, so with one direction every
    belief written into it is averaged with the same weights over the past:
        z_t = sum_j k_j e(x_{t-j}),   logits = U phi(z_t) + b.
    e (one number per token), the kernel k, the scalar function phi and the read-out are all free.
    tok: (B,T) composite tokens; ps: per factor (B,T,n) exact predictions.
    """
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(seed)
    B, T = tok.shape; V = proc.V
    J = proc.joint(ps); H = -(J * np.log(np.maximum(J, 1e-300))).sum(-1).mean()
    prev = np.concatenate([np.full((B, 1), V), tok[:, :-1]], 1)              # inputs, BOS = V
    lag = np.arange(T)[:, None] - np.arange(T)[None, :]
    Jj, prevj = jnp.asarray(J), jnp.asarray(prev)
    shapes = dict(e=(V + 1,), k=(T,), w=(hidden,), c=(hidden,), a=(hidden,), U=(V,), b=(V,))
    sizes = {n: int(np.prod(s)) for n, s in shapes.items()}

    def unpack(x):
        out, i = {}, 0
        for n, s in shapes.items():
            out[n] = x[i:i + sizes[n]].reshape(s); i += sizes[n]
        return out

    L = jnp.asarray(np.where(lag >= 0, lag, 0)); M = jnp.asarray((lag >= 0).astype(float))

    def predict(x):
        p = unpack(x)
        z = p["e"][prevj] @ (p["k"][L] * M).T                                  # (B,T)
        phi = z + jnp.tanh(z[..., None] * p["w"] + p["c"]) @ p["a"]
        return jax.nn.log_softmax(phi[..., None] * p["U"] + p["b"], -1)

    @jax.jit
    def vg(x):
        return jax.value_and_grad(lambda x: -(Jj * predict(x)).sum(-1).mean() - H + 1e-7 * (x ** 2).sum())(x)

    dg = proc.digits(); K = proc.K; decays = [max(filter_decay(f), 0.05) for f in proc.factors]
    vals = np.array([kl(p, np.full(p.shape[-1], 1 / p.shape[-1])).mean() for p in ps])
    starts = []
    def mk(alpha, th, name):
        e = np.zeros(V + 1)
        for k, f in enumerate(proc.factors):
            c = np.linspace(-1, 1, f.n); e[:V] += alpha[k] * c[dg[:, k]]
        U = e[:V] - e[:V].mean()
        x = np.concatenate([e, th ** np.arange(T), 0.5 * rng.standard_normal(hidden), rng.standard_normal(hidden),
                            0.01 * rng.standard_normal(hidden), U, np.zeros(V)])
        starts.append((name, x))
    for k in range(K):
        al = np.full(K, 0.02); al[k] = 1; mk(al, decays[k], f"keep {k}")
    for th in (min(decays), float(np.sqrt(np.prod(decays))) if K == 2 else np.mean(decays), max(decays)):
        # sum and difference codes are equivalent in law but not on a finite sample, so try both
        mk(np.array([1.0, 0.9, 0.8, 0.7][:K]), th, "share"); mk(np.array([0.7, -1.0, 0.8, -0.9][:K]), th, "share")
    for _ in range(n_random):
        mk(rng.standard_normal(K), rng.uniform(0.1, 0.95), "random")
    sols = []
    for name, x0 in starts:
        r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg(x)), x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxcor=20, ftol=1e-13, gtol=1e-9))
        q = np.exp(np.asarray(predict(r.x))); q = q.reshape(q.shape[:2] + proc.ns); ret = []
        for k in range(K):
            qk = q.sum(axis=tuple(j + 2 for j in range(K) if j != k)); ret.append(float(1 - kl(ps[k], qk).mean() / vals[k]))
        ex = kl(J, q.reshape(J.shape)).mean()
        sols.append(dict(start=name, frac=float(1 - ex / vals.sum()), retention=ret, x=r.x))
    sols.sort(key=lambda s: -s["frac"])
    pure = [s for s in sols if max(s["retention"]) > 0.95 * 1 and min(s["retention"]) < 0.05]
    return dict(best=sols[0], pure=pure[0] if pure else None,
                all=[(s["start"], round(s["frac"], 4), np.round(s["retention"], 2).tolist()) for s in sols])

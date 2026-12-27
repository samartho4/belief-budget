"""The exact filter is the ground truth for everything else, so test it against brute force."""
import itertools
import numpy as np
from beliefbudget.process import Factor, Process, factor_filter, factor_stats


def brute_force_next(f: Factor, x):
    """P(x_{t+1} | x_1..x_t) by summing over every hidden path."""
    t = len(x); n = f.n
    T = np.full((n, n), f.eps / (n - 1)); np.fill_diagonal(T, 1 - f.eps)
    E = np.full((n, n), f.u / (n - 1)); np.fill_diagonal(E, 1 - f.u)
    def joint(xs):
        ys = list(xs)
        if f.hard:
            ys = [(xs[i] - (xs[i - 1] if i else 0)) % n for i in range(len(xs))]
        tot = 0.0
        for path in itertools.product(range(n), repeat=len(ys)):
            pr = 1 / n * E[path[0], ys[0]]
            for i in range(1, len(ys)):
                pr *= T[path[i - 1], path[i]] * E[path[i], ys[i]]
            tot += pr
        return tot
    num = np.array([joint(list(x) + [k]) for k in range(n)])
    return num / num.sum()


def test_filter_matches_enumeration():
    rng = np.random.default_rng(0)
    for f in [Factor(2, .1, .2), Factor(3, .15, .3), Factor(4, .05, .4), Factor(2, .1, .2, True), Factor(3, .2, .25, True)]:
        for _ in range(6):
            x = rng.integers(0, f.n, 5)
            _, p = factor_filter(f, np.array([list(x) + [0]]))
            np.testing.assert_allclose(p[0, 5], brute_force_next(f, x), atol=1e-10)


def test_sampler_is_calibrated():
    """Sampled next symbols must follow the filter's probabilities."""
    for f in [Factor(3, .1, .3), Factor(2, .05, .25, True), Factor(5, .1, .4)]:
        proc = Process((f,)); d = proc.sample(40000, 12, 3)
        _, ps = proc.filter(d["xs"])
        p, x = ps[0][:, 6:], d["xs"][0][:, 6:]
        hit = np.take_along_axis(p, x[..., None], -1)[..., 0]
        # E[1{x=k}] = E[p_k]; and the log score matches the entropy
        ent = -(p * np.log(p)).sum(-1).mean()
        assert abs(-np.log(hit).mean() - ent) < 0.006


def test_hard_twin_has_identical_value():
    a = factor_stats(Factor(3, .1, .3), B=40000); b = factor_stats(Factor(3, .1, .3, True), B=40000)
    assert abs(a["value"] - b["value"]) < 1e-12 or abs(a["value"] - b["value"]) / a["value"] < 1e-9


def test_joint_factorises():
    proc = Process((Factor(2, .1, .2), Factor(3, .2, .3)))
    d = proc.sample(50, 8, 0); _, ps = proc.filter(d["xs"]); J = proc.joint(ps)
    np.testing.assert_allclose(J.sum(-1), 1)
    dg = proc.digits()
    for v in range(proc.V):
        np.testing.assert_allclose(J[..., v], ps[0][..., dg[v, 0]] * ps[1][..., dg[v, 1]])
    assert (proc.encode([np.array(dg[:, 0]), np.array(dg[:, 1])]) == np.arange(proc.V)).all()

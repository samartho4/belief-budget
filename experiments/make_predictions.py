"""Compute every theory's prediction from the processes alone and write them to disk.

Run once, before any of the main training runs. Output: results/predictions.json
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from beliefbudget.process import Process, kl
from beliefbudget.ctrain import Evaluator
from beliefbudget import theory as Th

EVAL_B, EVAL_SEED = 512, 4242          # the same contexts are used to score the transformers


def contexts(proc):
    ev = Evaluator(proc, spec.T, B=EVAL_B, seed=EVAL_SEED)
    return ev, [p.reshape(-1, p.shape[-1]) for p in ev.ps]


def whole_dims(curves, vals, dims, d):
    """Best way to hand out whole dimensions (no sharing)."""
    best = max(Th.allocations(dims, d), key=lambda a: sum(v * c[x] for v, c, x in zip(vals, curves, a)))
    return [float(c[x]) for c, x in zip(curves, best)], list(best)


def in_order(curves, dims, order, d):
    ret = [0.0] * len(dims); left = d
    for k in order:
        a = min(left, dims[k]); ret[k] = float(curves[k][a]); left -= a
    return ret


def predict(job):
    name, pd, widths = job; proc = spec.pload(pd); t0 = time.time()
    ev, ps = contexts(proc); vals = ev.values; dims = [f.dims for f in proc.factors]; K = proc.K
    # one belief on its own: retention as a function of the number of dimensions
    curves = []
    for f, p in zip(proc.factors, ps):
        one = Process((f,)); c = [0.0]
        for a in range(1, f.dims + 1):
            c.append(1.0 if a == f.dims else Th.linear_optimum(one, [p], a, n_random=2, n_struct=1)["retention"][0])
        curves.append(c)
    ib = [Th.ib_curve(p, seed=k) for k, p in enumerate(ps)]
    grid = np.linspace(0.02, 0.98, 49)
    rd = [(Th.rate_allocation(ib, total_value=g * vals.sum())["value"] / vals).tolist() for g in grid]
    rd_rate = [Th.rate_allocation(ib, total_value=g * vals.sum())["total_rate"] for g in grid]
    eta = np.concatenate([e.reshape(-1, e.shape[-1]) for e in ev.etas], 1); eta = eta - eta.mean(0)
    _, S, Vt = np.linalg.svd(eta, full_matrices=False)
    sub = np.random.default_rng(0).choice(len(eta), 6000, replace=False)
    out = dict(name=name, factors=pd, V=proc.V, D=proc.D, values=vals.tolist(), dims=dims, dim_curves=curves,
               rd_grid=grid.tolist(), rd_retention=rd, rd_rate_nats=rd_rate, widths={})
    for d in widths:
        lin = Th.linear_optimum(proc, ps, d, n_random=2, n_struct=5)
        wd, al = whole_dims(curves, vals, dims, d)
        var = Th.fixed_code_fit(proc, [p[sub] for p in ps], (eta @ Vt[:d].T)[sub])
        out["widths"][str(d)] = dict(
            best_code=dict(frac=lin["frac"], retention=lin["retention"]),
            whole_dims=dict(frac=float(np.dot(wd, vals) / vals.sum()), retention=wd, alloc=al),
            belief_variance=dict(frac=var["frac"], retention=var["retention"]),
            most_valuable=dict(retention=in_order(curves, dims, list(np.argsort(-vals)), d)))
    out["seconds"] = time.time() - t0
    print(name, "done", round(out["seconds"]), "s", flush=True)
    return out


def jobs():
    J = []
    for i, p in enumerate(spec.plain_set()): J.append((f"plain{i}", spec.pdict(p), list(range(1, min(p.D - 1, 6) + 1))))
    for i, p in enumerate(spec.mixed_set()): J.append((f"mixed{i}", spec.pdict(p), list(range(1, p.D))))
    J.append(("dims_vs_bits", spec.pdict(spec.dims_vs_bits()), [1, 2, 3, 4, 6, 8]))
    J.append(("two_easy_one_hard", spec.pdict(spec.two_easy_one_hard()), [1, 2]))
    for r in spec.E5_R: J.append((f"contest{r}", spec.pdict(spec.contest(r, True)), [1]))
    for i, p in enumerate(spec.share_pairs()): J.append((f"share{i}", spec.pdict(p), [1]))
    return J


if __name__ == "__main__":
    with Pool(2) as pool:
        res = pool.map(predict, jobs(), chunksize=1)
    json.dump({r["name"]: r for r in res}, open(os.path.join(spec.RES, "predictions.json"), "w"))

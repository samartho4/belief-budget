"""When does toy training become sensitive to a one-bit change? (PREREG.md, Addendum Q)

    python experiments/chaos.py [--workers 2]

Plain process 0 (four beliefs, seven read-out dimensions). Two widths (d = 3, which must give beliefs up, and
d = 8, which need not) and five peak learning rates (0.5 to 8 times the default 5e-3). For each seed: the base
run, the same run with the least significant bit of one starting weight flipped, and the same starting weights
with another data stream. Disagreement of two runs = half the variance over evaluation tokens of the difference
of their per-token losses; ratio = disagreement with the base run over that of two base runs with different seeds.

Outputs: results/chaos.json, results/runs_chaos.jsonl.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from beliefbudget import ctrain as CT  # noqa: E402
from experiments import spec  # noqa: E402

WIDTHS = [3, 8]
LR_MULT = [0.5, 1, 2, 4, 8]
SEEDS = list(range(900, 906))
VARIANTS = ["base", "flip", "other_data"]
STEPS = 5000
OUT = os.path.join(spec.RES, "runs_chaos.jsonl")
LOSS_DIR = os.path.join(spec.RES, "chaos_loss")


def one(job):
    d, mult, seed, variant = job
    t0 = time.time()
    proc = spec.plain_set()[0]
    mod = CT.Model(V=proc.V, T=spec.T, d=d)
    opt = CT.Opt(steps=STEPS, lr=5e-3 * mult)
    tr = CT.Trainer(mod, opt, proc, seed, 1.0)
    if variant == "flip":
        i = int(np.random.default_rng(seed + 55).integers(tr.p.size))
        tr.p.view(np.uint32)[i] ^= np.uint32(1)
    elif variant == "other_data":
        tr.rs = np.random.SeedSequence([seed + 1000, 987]).generate_state(4, np.uint64)
    ok = True
    try:
        tr.run(STEPS)
    except FloatingPointError:
        ok = False
    out = dict(d=d, mult=mult, seed=seed, variant=variant, ok=ok, seconds=round(time.time() - t0, 1))
    if ok:
        ev = CT.Evaluator(proc, spec.T, B=1024, seed=12345)
        q = CT.forward(mod, tr.p, ev.tok_in)["probs"]
        loss = -np.log(np.take_along_axis(q, ev.tok[..., None], -1)[..., 0].astype(np.float64) + 1e-12)
        os.makedirs(LOSS_DIR, exist_ok=True)
        np.save(os.path.join(LOSS_DIR, f"d{d}_m{mult}_s{seed}_{variant}.npy"), loss.astype(np.float32))
        sc = ev.score(q)
        out.update(frac=sc["frac"], retention=sc["retention"], mean_loss=float(loss.mean()),
                   p_md5=hashlib.md5(tr.p.tobytes()).hexdigest())
    return out


def dis(a, b):
    x = (a - b).ravel()
    return float(np.var(x) / 2)


def analyse(rows):
    L = lambda d, m, s, v: np.load(os.path.join(LOSS_DIR, f"d{d}_m{m}_s{s}_{v}.npy")).astype(np.float64)  # noqa: E731
    ok = {(x["d"], x["mult"], x["seed"], x["variant"]) for x in rows if x["ok"]}
    out = {}
    for d in WIDTHS:
        for m in LR_MULT:
            have = [s for s in SEEDS if (d, m, s, "base") in ok]
            if len(have) < 2:
                out[f"d{d}_x{m}"] = {"diverged": True}
                continue
            unrel = [dis(L(d, m, a, "base"), L(d, m, b, "base")) for a, b in zip(have[:-1], have[1:])]
            res = {"unrelated": float(np.mean(unrel)), "n_ok": len(have),
                   "mean_loss": float(np.mean([L(d, m, s, "base").mean() for s in have]))}
            for v in ["flip", "other_data"]:
                pv = [dis(L(d, m, s, "base"), L(d, m, s, v)) for s in have if (d, m, s, v) in ok]
                res[v] = float(np.mean(pv) / res["unrelated"]) if pv else None
            out[f"d{d}_x{m}"] = res
    chk = {}
    chk["Q1_stable_at_default"] = all(out[f"d{d}_x1"].get("flip", 1) is not None and out[f"d{d}_x1"]["flip"] < 0.05
                                      for d in WIDTHS)
    rho = {}
    for d in WIDTHS:
        r = [out[f"d{d}_x{m}"].get("flip") for m in LR_MULT if not out[f"d{d}_x{m}"].get("diverged")]
        r = [x for x in r if x is not None]
        if len(r) >= 3:
            ranks = np.argsort(np.argsort(r))
            rho[d] = float(np.corrcoef(ranks, np.arange(len(r)))[0, 1])
    chk["Q2_rises_with_learning_rate"] = bool(rho) and all(v >= 0.9 for v in rho.values())
    top = [out[f"d{d}_x{max(m for m in LR_MULT if not out[f'd{d}_x{m}'].get('diverged'))}"].get("flip") or 0
           for d in WIDTHS]
    chk["Q3_sensitive_at_high_rate"] = max(top) > 0.3
    out["spearman_flip_vs_lr"] = rho
    out["checks"] = chk
    return out


def main(workers):
    jobs = [(d, m, s, v) for d in WIDTHS for m in LR_MULT for s in SEEDS for v in VARIANTS]
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            x = json.loads(line)
            done.add((x["d"], x["mult"], x["seed"], x["variant"]))
    todo = [j for j in jobs if j not in done]
    print(f"{len(todo)} runs to do", flush=True)
    with Pool(workers) as pool, open(OUT, "a") as f:
        for res in pool.imap_unordered(one, todo):
            f.write(json.dumps(res) + "\n")
            f.flush()
    rows = [json.loads(line) for line in open(OUT)]
    out = analyse(rows)
    json.dump(out, open(os.path.join(spec.RES, "chaos.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.workers)

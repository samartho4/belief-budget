"""Does a too-small toy model keep the same belief when its training is barely changed? (PREREG.md, Addendum P)

    python experiments/instability.py [--workers 2]

The contest of experiment E5: a one-dimensional residual stream must choose between a slow belief and a fast one.
For each seed, five runs that share everything except one thing:
    base        the run as in E5
    replay      the same run again (checks that training is deterministic)
    flip        the least significant bit of one starting weight flipped
    other_data  the same starting weights, another data stream
    other_init  other starting weights, the same data stream
Which belief a run keeps: retention above 0.5 (retention 1 = kept fully, 0 = not at all).

Outputs: results/instability.json, results/runs_instability.jsonl.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from beliefbudget import ctrain as CT  # noqa: E402
from experiments import spec  # noqa: E402

CONDITIONS = [("hard", 1.0), ("hard", 2.0), ("plain", 1.0)]
SEEDS = list(range(600, 624))
VARIANTS = ["base", "flip", "other_data", "other_init"]
REPLAY_SEEDS = SEEDS[:4]
MARKS = [250, 500, 1000, 2000, 4000, 7000]
OUT = os.path.join(spec.RES, "runs_instability.jsonl")


def trainer(kind, r, seed, variant):
    proc = spec.contest(r, kind == "hard")
    mod = CT.Model(V=proc.V, T=spec.T, d=1)
    opt = CT.Opt(steps=7000)
    tr = CT.Trainer(mod, opt, proc, seed, 1.0)
    if variant == "flip":
        i = int(np.random.default_rng(seed + 55).integers(tr.p.size))
        tr.p.view(np.uint32)[i] ^= np.uint32(1)
    elif variant == "other_data":
        tr.rs = np.random.SeedSequence([seed + 1000, 987]).generate_state(4, np.uint64)
    elif variant == "other_init":
        tr.p = mod.init(10_000 + seed + 1000)
    return proc, tr


def one(job):
    kind, r, seed, variant = job
    t0 = time.time()
    proc, tr = trainer(kind, r, seed, variant)
    ev = CT.Evaluator(proc, spec.T, B=1024, seed=12345)
    hist = []
    for s in MARKS:
        tr.run(s - tr.step)
        sc = ev.model(tr)
        hist.append(dict(step=s, retention=sc["retention"], frac=sc["frac"]))
    return dict(kind=kind, r=r, seed=seed, variant=variant, hist=hist, final=hist[-1]["retention"],
                p_md5=__import__("hashlib").md5(tr.p.tobytes()).hexdigest(), seconds=round(time.time() - t0, 1))


def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5:
        return "slow"
    if fast > 0.5 and slow <= 0.5:
        return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"


def analyse(rows):
    out = {}
    for kind, r in CONDITIONS:
        R = {(x["seed"], x["variant"]): x for x in rows if x["kind"] == kind and x["r"] == r}
        base = {s: kept(R[(s, "base")]["final"]) for s in SEEDS if (s, "base") in R}
        p = {k: sum(v == k for v in base.values()) / len(base) for k in set(base.values())}
        chance = float(sum(q * q for q in p.values()))
        res = {"base_split": {k: round(v, 3) for k, v in p.items()}, "chance_agreement": chance}
        for v in ["flip", "other_data", "other_init"]:
            pairs = [(base[s], kept(R[(s, v)]["final"])) for s in SEEDS if (s, v) in R]
            res[v] = {"agreement": float(np.mean([a == b for a, b in pairs])), "n": len(pairs)}
            # when does the outcome separate? agreement at each mark
            res[v]["by_step"] = {m: float(np.mean([kept(R[(s, "base")]["hist"][i]["retention"]) ==
                                                   kept(R[(s, v)]["hist"][i]["retention"]) for s in SEEDS
                                                   if (s, v) in R])) for i, m in enumerate(MARKS)}
        rep = [(R[(s, "base")]["p_md5"], R[(s, "replay")]["p_md5"]) for s in REPLAY_SEEDS if (s, "replay") in R]
        res["replay_identical"] = bool(rep) and all(a == b for a, b in rep)
        out[f"{kind}_r{r}"] = res
    hard = [out[f"hard_r{r}"] for k, r in CONDITIONS if k == "hard"]
    mean = lambda v: float(np.mean([h[v]["agreement"] for h in hard]))  # noqa: E731
    out["checks"] = {
        "P1_data_does_not_decide": mean("other_data") >= 0.8,
        "P2_one_bit_does_not_decide": mean("flip") >= 0.9,
        "P3_start_decides": all(abs(h["other_init"]["agreement"] - h["chance_agreement"]) <= 0.15 for h in hard),
        "P4_replay_identical": all(out[f"{k}_r{r}"]["replay_identical"] for k, r in CONDITIONS),
    }
    return out


def main(workers):
    jobs = [(k, r, s, v) for k, r in CONDITIONS for s in SEEDS for v in VARIANTS]
    jobs += [(k, r, s, "replay") for k, r in CONDITIONS for s in REPLAY_SEEDS]
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            x = json.loads(line)
            done.add((x["kind"], x["r"], x["seed"], x["variant"]))
    todo = [j for j in jobs if j not in done]
    print(f"{len(todo)} runs to do", flush=True)

    def replay_as_base(j):  # a replay is the base run, done again
        return (j[0], j[1], j[2], "base") if j[3] == "replay" else j
    with Pool(workers) as pool, open(OUT, "a") as f:
        for j, res in zip(todo, pool.imap(one, [replay_as_base(j) for j in todo])):
            res["variant"] = j[3]
            f.write(json.dumps(res) + "\n")
            f.flush()
    rows = [json.loads(line) for line in open(OUT)]
    out = analyse(rows)
    json.dump(out, open(os.path.join(spec.RES, "instability.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.workers)

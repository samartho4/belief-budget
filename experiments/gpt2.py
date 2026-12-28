"""GPT-2-style models (LayerNorm, learned absolute positions): do the rules hold?

LayerNorm and position embeddings use up an unknown number of dimensions, so each theory is allowed the
width at which its own predicted total is closest to the model's total.
"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import load, predictions, half_times, in_order, rd_at, spec

P = predictions(); H = half_times(load("gpt2_wide")); out = {}
for label, rows in (("easy", [r for r in load("robust") if r["tags"]["variant"] == "gpt2_style"]), ("some hard", load("gpt2_mixed"))):
    E = collections.defaultdict(list); keep = collections.defaultdict(list)
    for r in rows:
        p = P[r["name"]]; val = np.array(p["values"]); obs = np.array(r["final"]["retention"]); f = r["final"]["frac"]
        if not .03 < f < .97: continue
        fam = dict(best_code=[np.array(w["best_code"]["retention"]) for w in p["widths"].values()],
                   belief_variance=[np.array(w["belief_variance"]["retention"]) for w in p["widths"].values()],
                   most_valuable=[np.array(w["most_valuable"]["retention"]) for w in p["widths"].values()],
                   learned_first=[in_order(p["dim_curves"], p["dims"], list(np.argsort(H[r["name"]])), d) for d in range(1, p["D"])])
        for k, c in fam.items():
            c = c + [np.ones(len(val))]; t = [float(np.dot(x, val) / val.sum()) for x in c]
            pred = c[int(np.argmin(np.abs(np.array(t) - f)))]; E[k].append(np.abs(pred - obs).mean())
            if k == "best_code":
                for b, x, o in zip(r["factors"], pred, obs):
                    if x > .5: keep[b["hard"]].append(o > .5)
        E["rate_distortion"].append(np.abs(rd_at(p, f) - obs).mean()); E["equal_shares"].append(np.abs(f - obs).mean())
    out[label] = {k: float(np.mean(v)) for k, v in E.items()} | dict(n=len(E["best_code"]), hard_kept=float(np.mean(keep[True])) if keep[True] else None, easy_kept=float(np.mean(keep[False])))
    print(label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(out[label].items(), key=lambda z: str(z[1]))})
json.dump(out, open(os.path.join(spec.RES, "gpt2.json"), "w"))

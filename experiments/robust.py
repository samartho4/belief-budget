"""Do the rules survive other architectures and training settings? (four random plain processes)"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import load, predictions, half_times, theory_retentions, in_order, spec

P = predictions(); H = half_times(load("plain_wide")); E = collections.defaultdict(lambda: collections.defaultdict(list)); shift = collections.defaultdict(list)
for r in load("robust") + [dict(r, tags=dict(r["tags"], variant="standard")) for r in load("plain") if r["name"] in ("plain0", "plain2", "plain3", "plain4")]:
    p = P[r["name"]]; d = r["tags"]["d"]; v = r["tags"]["variant"]; obs = np.array(r["final"]["retention"]); f = r["final"]["frac"]
    if v == "gpt2_style":
        # LayerNorm and position embeddings use up dimensions: compare with the theory width of equal total
        W = [int(k) for k in p["widths"]] + [p["D"]]; F = [p["widths"][str(k)]["best_code"]["frac"] if str(k) in p["widths"] else 1.0 for k in W]
        if f > .97 or f < .05: continue
        de = W[int(np.argmin(np.abs(np.array(F) - f)))]; shift[r["name"]].append(d - de); 
        if str(de) not in p["widths"]: continue
        d = de
    if str(d) not in p["widths"]: continue
    th = theory_retentions(p, d, f, H[r["name"]])
    for k, t in th.items(): E[v][k].append(float(np.abs(t - obs).mean()))
    E[v]["frac_gap"].append(p["widths"][str(d)]["best_code"]["frac"] - f)
out = {v: {k: float(np.mean(x)) for k, x in e.items()} | dict(n=len(e["best_code"])) for v, e in E.items()}
json.dump(dict(errors=out, shift={k: v for k, v in shift.items()}), open(os.path.join(spec.RES, "robust.json"), "w"))
print(f"{'variant':12s} n   best code  learned first  rate-distortion  variance  valuable   shortfall")
for v, e in out.items(): print(f"{v:12s} {e['n']:3d}  {e['best_code']:.3f}      {e['learned_first']:.3f}          {e['rate_distortion']:.3f}            {e['belief_variance']:.3f}     {e['most_valuable']:.3f}      {e['frac_gap']:.3f}")
print("GPT-2 style: dimensions used up by LayerNorm and positions:", {k: np.round(np.mean(v), 1) for k, v in shift.items()}, "all", np.round(np.mean([x for v in shift.values() for x in v]), 2))

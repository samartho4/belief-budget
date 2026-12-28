"""Width-1 stream, one attention filter: best achievable retention for the nine pairs of E4."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from beliefbudget import ctrain as CT, theory as Th

out = []
for i, p in enumerate(spec.share_pairs()):
    ev = CT.Evaluator(p, spec.T, B=512, seed=4242)      # same contexts as the transformers are scored on
    r = Th.one_filter_optimum(p, ev.tok, ev.ps, n_random=2, maxiter=1500)
    mem = [-1 / np.log(max(Th.filter_decay(f), 1e-3)) for f in p.factors]
    out.append(dict(pair=i, memory=mem, best=dict(frac=r["best"]["frac"], retention=r["best"]["retention"]), all=r["all"]))
    print(i, np.round(mem, 2), round(r["best"]["frac"], 3), np.round(r["best"]["retention"], 2), r["all"][:4], flush=True)
json.dump(out, open(os.path.join(spec.RES, "one_filter.json"), "w"))

"""Extras that are NOT in the spec: longer training (is the loss really flat?) and more seeds
(how often does each outcome occur?). Same optimizer settings. Saved to results_extra.json."""
import json, os, time
import numpy as np
import run_all as M
from train import Opt, run_condition

OUT = os.path.join(M.HERE, "results_extra.json")
C = {c.name: c for c in M.CONDITIONS}
RUNS = [  # (name, condition, base_seed)
    ("A2_S8_2xlength", C["A2_S8"]._replace(steps=12000), 0),
    ("C3_seeds4-7_2xlength", C["C3"]._replace(steps=14000, seeds=4), 4),
    ("A1_d1_2xlength", C["A1_d1"]._replace(steps=12000), 0),
    ("C2_moreseeds", C["C2"]._replace(seeds=8), 8),
    ("C3_moreseeds", C["C3"]._replace(seeds=8), 8),
    ("A1_d1_moreseeds", C["A1_d1"]._replace(seeds=8), 3),
]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name, c, base in RUNS:
    if name in res:
        continue
    print(f"=== {name} {c}", flush=True)
    t = time.time()
    r, _ = run_condition(c, Opt(), base_seed=base, chunk=1000)
    res[name] = r
    json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
    print(f"--- {name}: seeds {r['seeds']} ret1 {np.round(r['retention_1'], 4).tolist()} ret2 {np.round(r['retention_2'], 4).tolist()} "
          f"excess {np.round(r['excess_loss_joint'], 5).tolist()} ({time.time() - t:.0f}s)", flush=True)

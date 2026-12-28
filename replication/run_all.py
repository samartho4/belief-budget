"""Run every condition in the spec, one after the other, saving after each one.

usage: python run_all.py [name-prefix ...]      (no argument: everything not yet in results.json)
"""
import json
import os
import pickle
import sys
import time

import jax
import numpy as np

from process import Factor
from train import Condition, Opt, run_condition

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results.json")
PARAMS = os.path.join(HERE, "params")

F1, F2 = Factor(2, 0.03, 0.2749), Factor(12, 0.02, 0.6)
B1 = Factor(2, 0.10, 0.1046)
SLOW, FAST = Factor(2, 0.02, 0.1797), Factor(2, 0.21, 0.0172)
P, Q, Q_HARD = Factor(2, 0.10, 0.2384), Factor(2, 0.02, 0.25), Factor(2, 0.02, 0.25, hard=True)

CONDITIONS = [
    Condition("A1_d1", F1, F2, d=1, seeds=3),
    Condition("A1_d2", F1, F2, d=2, seeds=3),
    Condition("A1_d4", F1, F2, d=4, seeds=3),
    Condition("A2_S2", F1, F2, d=16, seeds=3, readout="noisy", S=2.0),
    Condition("A2_S8", F1, F2, d=16, seeds=3, readout="noisy", S=8.0),
    Condition("B1", B1, B1, d=1, seeds=6),
    Condition("B2", SLOW, FAST, d=1, seeds=6),
    Condition("B3", SLOW, FAST, d=8, seeds=6, readout="rank1"),
    Condition("C1", P, Q, d=1, seeds=6, steps=7000),
    Condition("C2", P, Q_HARD, d=1, seeds=8, steps=7000),
    Condition("C3", P, Q_HARD, d=1, seeds=8, steps=7000, noise_first=2000),
    Condition("C4", P, Q_HARD, d=8, seeds=2, steps=7000),
]


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(name, res, params):
    os.makedirs(PARAMS, exist_ok=True)
    with open(os.path.join(PARAMS, name + ".pkl"), "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, params), f)
    allres = load()
    allres[name] = res
    tmp = OUT + ".tmp"
    json.dump(allres, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT)


def main():
    want = sys.argv[1:]
    for c in CONDITIONS:
        if (want and not any(c.name.startswith(w) for w in want)) or (not want and c.name in load()):
            continue
        print(f"=== {c}", flush=True)
        t = time.time()
        res, params = run_condition(c, Opt())
        save(c.name, res, params)
        print(f"--- {c.name}: ret1 {np.round(res['retention_1'], 4).tolist()} ret2 {np.round(res['retention_2'], 4).tolist()} "
              f"excess {np.round(res['excess_loss_joint'], 5).tolist()} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

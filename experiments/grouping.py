"""Addendum A: in a width-2 stream with four equally valuable beliefs, which beliefs share a direction?"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from score import load
from beliefbudget import ctrain as CT

out = []
for r in load("grouping"):
    proc = spec.pload(r["factors"]); ev = CT.Evaluator(proc, spec.T, B=256, seed=777)
    p = np.load(os.path.join(spec.RES, "params", "grouping", r["key"] + ".npy")); mod = CT.Model(V=proc.V, T=spec.T, **r["mod"])
    fin = CT.forward(mod, p, ev.tok_in, want_res=True, want_probs=False)["res"][-1].reshape(-1, 2).astype(float)
    X = np.stack([np.log(q[..., 1] / q[..., 0]).ravel() for q in ev.ps], 1); X = (X - X.mean(0)) / X.std(0)
    # whiten the stream so that angles do not depend on an arbitrary linear map of it
    fin -= fin.mean(0); w, U = np.linalg.eigh(np.cov(fin.T)); F = fin @ U / np.sqrt(w)
    B = np.linalg.lstsq(X, F, rcond=None)[0]                       # (4 beliefs, 2): direction of each belief
    n = np.linalg.norm(B, axis=1); C = np.abs(B @ B.T) / np.outer(n, n)
    pairs = {(0, 2): ((0, 2), (1, 3)), (0, 1): ((0, 1), (2, 3)), (0, 3): ((0, 3), (1, 2))}
    s = {k: float(min(C[a], C[b])) for k, (a, b) in pairs.items()}
    best = max(s, key=s.get)
    out.append(dict(kind=r["name"], seed=r["seed"], frac=r["final"]["frac"], retention=r["final"]["retention"], cos=C.round(3).tolist(),
                    pairing={(0, 2): "same memory", (0, 1): "crossed", (0, 3): "crossed"}[best], tightness=s[best]))
json.dump(out, open(os.path.join(spec.RES, "grouping.json"), "w"))
for o in out: print(o["kind"], o["seed"], round(o["frac"], 3), np.round(o["retention"], 2), o["pairing"], round(o["tightness"], 2), "|cos| slow-slow", o["cos"][0][2], "fast-fast", o["cos"][1][3], "slow-fast", round(float(np.mean([o["cos"][0][1], o["cos"][0][3], o["cos"][2][1], o["cos"][2][3]])), 2))

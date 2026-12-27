"""Linear probes on the saved narrow models: true beliefs, predicted mixture, all layers concatenated."""
import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from score import load
from beliefbudget import ctrain as CT, theory as Th

EVAL_SEED = 777      # fresh contexts, not the ones used for scoring


def r2(X, y, ntr):
    A = np.c_[X, np.ones(len(X))]; m, s = X[:ntr].mean(0), X[:ntr].std(0) + 1e-9
    A = np.c_[(X - m) / s, np.ones(len(X))]
    w = np.linalg.lstsq(A[:ntr], y[:ntr], rcond=None)[0]; P = A[ntr:] @ w; yt = y[ntr:]
    return float(1 - ((yt - P) ** 2).sum() / ((yt - yt.mean(0)) ** 2).sum())


def probe_run(r, ev, code=None):
    """R^2 from the final stream and from all layers together, for each true belief and for `code`."""
    mod = CT.Model(V=ev.proc.V, T=spec.T, **r["mod"])
    p = np.load(os.path.join(spec.RES, "params", r["exp"], r["key"] + ".npy"))
    res = CT.forward(mod, p, ev.tok_in, want_res=True, want_probs=False)["res"].astype(np.float64)     # (S,B,T,d)
    S, B, T, d = res.shape; ntr = (B // 2) * T
    allL = res.transpose(1, 2, 0, 3).reshape(B * T, S * d); fin = res[-1].reshape(B * T, d); out = {}
    for nm, X in (("final", fin), ("all_layers", allL)):
        out[nm] = [r2(X, e.reshape(B * T, -1)[:, :-1], ntr) for e in ev.etas]          # n-1 free coordinates of the belief
        if code is not None: out[nm + "_code"] = r2(X, code, ntr)
    return out


def main():
    out = dict(share=[], staircase=[])
    cache = {}
    for r in load("share"):
        nm = r["name"]
        if nm not in cache:
            proc = spec.pload(r["factors"]); ev = CT.Evaluator(proc, spec.T, B=512, seed=EVAL_SEED)
            ps = [p.reshape(-1, 2) for p in ev.ps]; lin = Th.linear_optimum(proc, ps, 1)
            cache[nm] = (ev, Th.logit_coords(ps) @ lin["A"], lin["retention"])
        ev, code, _ = cache[nm]
        out["share"].append(dict(arm=r["tags"]["arm"], pair=r["tags"]["pair"], seed=r["seed"], retention=r["final"]["retention"], **probe_run(r, ev, code)))
    st = load("staircase")
    if st:
        proc = spec.pload(st[0]["factors"]); ev = CT.Evaluator(proc, spec.T, B=256, seed=EVAL_SEED)
        for r in st:
            out["staircase"].append(dict(d=r["tags"]["d"], seed=r["seed"], retention=r["final"]["retention"], **probe_run(r, ev)))
    json.dump(out, open(os.path.join(spec.RES, "probes.json"), "w"))
    return out


if __name__ == "__main__":
    o = main()
    print("width-1 stream, by pair: retention | R2 true beliefs (final) | R2 true (all layers) | R2 mixture (final)")
    for r in o["share"]:
        if r["arm"] == "stream1": print(r["pair"], r["seed"], np.round(r["retention"], 2), np.round(r["final"], 2), np.round(r["all_layers"], 2), round(r["final_code"], 3))
    for r in o["staircase"]: print(r["d"], r["seed"], np.round(r["retention"], 2), np.round(r["all_layers"], 2))

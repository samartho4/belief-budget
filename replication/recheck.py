"""Independent re-evaluation of saved models: loop-based numpy transformer + numpy filter written
separately from process.py, on fresh sequences drawn step by step with numpy's RNG."""
import json, pickle
import numpy as np
from types import SimpleNamespace
from test_model import reference_stream

rng = np.random.default_rng(12345)
T, N = 32, 512

def simulate(n, eps, u, hard):
    X = np.zeros((N, T), int); P = np.zeros((N, T, n))
    for i in range(N):
        c = rng.integers(n); s = 0; bel = np.ones(n) / n        # bel: P(c_t | past)
        for t in range(T):
            if t > 0 and rng.random() < eps:
                c = rng.choice([a for a in range(n) if a != c])
            y = c if rng.random() >= u else rng.choice([a for a in range(n) if a != c])
            py = np.array([sum(bel[a] * ((1 - u) if a == b else u / (n - 1)) for a in range(n)) for b in range(n)])
            if hard:
                P[i, t] = [py[(k - s) % n] for k in range(n)]
                s = (s + y) % n; X[i, t] = s
            else:
                P[i, t] = py; X[i, t] = y
            like = np.array([(1 - u) if a == y else u / (n - 1) for a in range(n)])
            post = bel * like; post /= post.sum()
            bel = np.array([sum(post[a] * ((1 - eps) if a == b else eps / (n - 1)) for a in range(n)) for b in range(n)])
    return X, P

R = json.load(open("results.json"))
for name in ["A1_d1", "A1_d2", "B2", "B3", "C1", "C2", "C3", "C4"]:
    c = R[name]["condition"]; f1, f2 = c["f1"], c["f2"]
    x1, p1 = simulate(**f1); x2, p2 = simulate(**f2)
    tok = x1 * f2["n"] + x2
    inp = np.concatenate([np.full((N, 1), f1["n"] * f2["n"]), tok[:, :-1]], 1)
    params = pickle.load(open(f"params/{name}.pkl", "rb"))
    line = []
    for s in range(min(3, len(R[name]["seeds"]))):
        p = {"emb": params["emb"][s], "layers": [{k: v[s] for k, v in L.items()} for L in params["layers"]]}
        o = {k: v[s] for k, v in params["out"].items()}
        r = reference_stream(p, inp, None)
        z = (r @ o["down"] @ o["w"] if "down" in o else r @ o["w"]) + o["b"]
        q = np.exp(z - z.max(-1, keepdims=True)); q /= q.sum(-1, keepdims=True)
        q = q.reshape(N, T, f1["n"], f2["n"])
        ret = [1 - (pk * np.log(pk / qk)).sum(-1).mean() / (pk * np.log(pk * pk.shape[-1])).sum(-1).mean()
               for pk, qk in ((p1, q.sum(3)), (p2, q.sum(2)))]
        line.append(f"({ret[0]:.3f},{ret[1]:.3f}) vs ({R[name]['retention_1'][s]:.3f},{R[name]['retention_2'][s]:.3f})")
    print(f"{name}: recheck vs saved  " + "   ".join(line), flush=True)

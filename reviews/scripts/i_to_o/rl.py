"""Independent loader for the review (does not import the project's analysis code)."""
import numpy as np, json, os
R = "/home/claude/belief-budget/results/pythia"
VOCAB = 50304
FINAL = 143000
_T = np.load(f"{R}/text.npz")
toks = _T["test_tokens"].astype(np.int64)
S, L1 = toks.shape
L = L1 - 1
tgt = toks[:, 1:].reshape(-1)
prev = toks[:, :-1].reshape(-1)
uni = np.load(f"{R}/counts.npz")["unigram"].astype(np.float64)
u = -np.log((uni[tgt] + 0.5) / (uni.sum() + 0.5 * VOCAB))
doc = np.unique(_T["test_doc"][:, 1:].reshape(-1), return_inverse=True)[1]
domain = _T["test_domain"][:, 1:].reshape(-1)
pos = np.tile(np.arange(L), S)
seq = np.repeat(np.arange(S), L)
kinds = np.load(f"{R}/kinds.npy", allow_pickle=True)

def loss(name, step, window=False):
    sub = "loss_window" if window else "loss"
    return np.load(f"{R}/{sub}/{name}/test/step{step}.npy").reshape(-1).astype(np.float64)

def steps(name):
    d = f"{R}/loss/{name}/test"
    return sorted(int(f[4:-4]) for f in os.listdir(d)) if os.path.isdir(d) else []

ref_final = loss("pythia-410m", FINAL)
ref2_final = loss("pythia-410m-seed1", FINAL)
g, g2 = u - ref_final, u - ref2_final
m = (g > 1) & (g2 > 1)

def corr(a, b, w=None):
    if w is None:
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    w = w / w.sum(); a = a - (w * a).sum(); b = b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))

def hv(x, w=None):
    """half the variance (the project's 'disagreement')"""
    if w is None:
        return float(np.var(x) / 2)
    w = w / w.sum(); mu = (w * x).sum()
    return float((w * (x - mu) ** 2).sum() / 2)

def doc_boot(n, seed=0):
    rng = np.random.default_rng(seed)
    nd = int(doc.max()) + 1
    for _ in range(n):
        yield rng.multinomial(nd, np.full(nd, 1 / nd)).astype(np.float64)[doc]

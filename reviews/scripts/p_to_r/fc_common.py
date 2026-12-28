import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
from phase3 import setup
from analyse import load_loss
from common import scored_steps
CAP=20.0
_D=None
def mask():
    global _D
    if _D is None:
        D,_=setup(); _D=D
    return _D["m"] & (_D["doc"] != 37), _D
def Y(run, step, m, cap=CAP):
    return np.minimum(load_loss(run, step), cap)[m]
def Lmean(run, step):
    return float(load_loss(run, step).mean())
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def skill(f, base, t):
    b = base + (t.mean() - base.mean()); f = f + (t.mean() - f.mean())
    return 1 - ((f - t) ** 2).sum() / ((b - t) ** 2).sum()

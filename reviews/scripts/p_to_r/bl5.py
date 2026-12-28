import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4, rules as R
from analyse import load_loss
from common import TEST_MODELS
D,_=P4.setup(); cap=20.0
for k in ["traj","traj2","ref_final","ref2_final"]: D[k]=np.minimum(D[k],cap)
D["m"]=D["m"]&(D["doc"]!=37); m=D["m"]
def affine_err(y, x):
    X=np.column_stack([np.ones(m.sum()),x[m]]); c,*_=np.linalg.lstsq(X,y[m],rcond=None); return y[m]-X@c
print("share of the frozen baseline's error removed by: (a) the 410m path state + constant [reported 'path'], (b) an affine map of the 410m FINAL state, (c) affine map of the path state")
for n in TEST_MODELS:
    y0=np.minimum(load_loss(n,143000),cap); y1=np.minimum(load_loss(n+"-seed1",143000),cap)
    e0,e1=P4.null_error(D,y0,0),P4.null_error(D,y1,1); null=((e0[m]**2).mean()+(e1[m]**2).mean())/2
    r0,r1=P4.residual(D,y0,0),P4.residual(D,y1,1); q=((r0[m]**2).mean()+(r1[m]**2).mean())/2
    a0,a1=affine_err(y0,D["ref_final"]),affine_err(y1,D["ref2_final"]); qa=((a0**2).mean()+(a1**2).mean())/2
    lf0,_=R.learned_first(D["traj"],y0.mean(),np.ones_like(y0)); lf1,_=R.learned_first(D["traj2"],y1.mean(),np.ones_like(y1))
    b0,b1=affine_err(y0,lf0),affine_err(y1,lf1); qb=((b0**2).mean()+(b1**2).mean())/2
    cova,_,_=P4.wstats(a0,a1,np.ones(len(a0)))
    print(f"{n}: (a) path {1-q/null:.3f} | (b) affine 410m final {1-qa/null:.3f} (its shared residual {cova/null:.3f}) | (c) affine path {1-qb/null:.3f}")

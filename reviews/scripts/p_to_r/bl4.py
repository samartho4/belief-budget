import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4, rules as R
from analyse import load_loss
from common import TEST_MODELS
D,_=P4.setup(); cap=20.0
for k in ["traj","traj2","ref_final","ref2_final"]: D[k]=np.minimum(D[k],cap)
D["m"]=D["m"]&(D["doc"]!=37); m=D["m"]
st0=list(D["steps"]); st1=list(D["steps2"])
def anchor(path, step): return D["traj"][st0.index(step)] if path==0 else D["traj2"][st1.index(step)]
print("early share = path/(path+sys) against different anchors (anchor = 410m state at that step + constant)")
for n in TEST_MODELS:
    y0=np.minimum(load_loss(n,143000),cap); y1=np.minimum(load_loss(n+"-seed1",143000),cap)
    r0,r1=P4.residual(D,y0,0),P4.residual(D,y1,1)
    q=((r0[m]**2).mean()+(r1[m]**2).mean())/2
    cov,_,_=P4.wstats(r0[m],r1[m],np.ones(m.sum()))
    out=[]
    for a in [16000,32000,64000,143000]:
        e0=y0-(anchor(0,a)+(y0.mean()-anchor(0,a).mean())); e1=y1-(anchor(1,a)+(y1.mean()-anchor(1,a).mean()))
        null=((e0[m]**2).mean()+(e1[m]**2).mean())/2
        ce,_,_=P4.wstats(e0[m],e1[m],np.ones(m.sum()))
        out.append(f"@{a//1000}k: early {(null-q)/(null-q+cov):.2f} (sys/null {cov/null:.3f}; cov(e0,e1)/null {ce/null:.2f})")
    print(f"{n}: "+"; ".join(out))

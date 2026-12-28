import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4
from analyse import load_loss
from common import TEST_MODELS
D0,_=P4.setup()
raw={k:D0[k].copy() for k in ["traj","traj2","ref_final","ref2_final"]}
mb=D0["m"]&(D0["doc"]!=37)
Yraw={n:(load_loss(n,143000),load_loss(n+"-seed1",143000)) for n in TEST_MODELS+["pythia-410m"]}
for n in TEST_MODELS+["pythia-410m"]:
    a,b=Yraw[n]; print(n,"tokens in mask above 10/15/20 nats (run0,run1):",[(int((a[mb]>c).sum()),int((b[mb]>c).sum())) for c in [10,15,20]], "max", round(float(a[mb].max()),1), round(float(b[mb].max()),1))
for cap in [10.0,15.0,20.0,1e9]:
    D=dict(D0); 
    for k in raw: D[k]=np.minimum(raw[k],cap)
    D["m"]=mb; w=np.ones(len(mb)); row=[]
    for n in TEST_MODELS:
        y0,y1=(np.minimum(x,cap) for x in Yraw[n])
        d=P4.decompose(D,y0,y1,w)
        row.append(f"{n[7:]}: p{d['path_share']:.3f} s{d['systematic_share']:.3f} n{d['noise_share']:.3f} e{d['path_share']/(d['path_share']+d['systematic_share']):.3f}")
    a,b=(np.minimum(x,cap) for x in Yraw["pythia-410m"])
    cov,v0,v1=P4.wstats(a[mb],b[mb],np.ones(mb.sum()))
    print(f"cap {cap:g}: "+" | ".join(row)+f" | 410m shared {cov/((v0+v1)/2):.3f}")
# with doc 37 included (cap 20)
D=dict(D0)
for k in raw: D[k]=np.minimum(raw[k],20.0)
D["m"]=D0["m"]; w=np.ones(len(D0["m"]))
print("cap 20, doc 37 IN: "+" | ".join(f"{n[7:]}: p{d['path_share']:.3f} s{d['systematic_share']:.3f} n{d['noise_share']:.3f}" for n in TEST_MODELS for d in [P4.decompose(D,*(np.minimum(x,20.0) for x in Yraw[n]),w)]))

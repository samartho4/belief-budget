import numpy as np
from fc_common import *
from analyse import load_loss
from common import scored_steps
m_frozen, D = mask()
u=D["u"]; doc=D["doc"]
g160=np.minimum(u-np.minimum(load_loss("pythia-160m",100000),20),99); g160b=u-np.minimum(load_loss("pythia-160m-seed1",100000),20)
masks={"frozen (410m gains>1 both runs)":m_frozen, "all tokens, doc 37 out":(doc!=37), "160m gains>1 both runs (not target-selected)":(g160>1)&(g160b>1)&(doc!=37)}
runs=["pythia-70m","pythia-70m-seed1","pythia-160m","pythia-160m-seed1"]
st=[(r,s,Lmean(r,s)) for r in runs for s in scored_steps(r,"test") if Lmean(r,s)<=3.0]
Ls=np.array([x[2] for x in st])
for name,m in masks.items():
    Ys=np.stack([Y(r,s,m) for r,s,_ in st]); X=np.column_stack([np.ones_like(Ls),Ls-Ls.mean()]); c,*_=np.linalg.lstsq(X,Ys,rcond=None)
    base=(Y("pythia-160m",100000,m)+Y("pythia-160m-seed1",100000,m))/2
    out=[]
    for t in ["pythia-410m","pythia-410m-seed1"]:
        y=Y(t,143000,m); Lt=Lmean(t,143000); f=c[0]+c[1]*(Lt-Ls.mean()); f=f+(y.mean()-f.mean()); b=base+(y.mean()-base.mean())
        u_=b-y; v=b-f; lam=(u_*v).sum()/(v*v).sum()
        out.append(f"skill {skill(f,base,y):+.3f} corr {corr(v,u_):+.3f} best-amp skill {skill(b-lam*v,base,y):+.3f}")
    # clean cross-run size-step correlation
    l=lambda r: np.mean([Y(r,s,m) for s in [64000,100000,143000]],0)
    d0=l("pythia-160m")-l("pythia-70m"); d1=l("pythia-160m-seed1")-l("pythia-70m-seed1")
    y0=Y("pythia-410m",143000,m); y1=Y("pythia-410m-seed1",143000,m)
    cc=np.mean([corr(d0,y0-l("pythia-160m-seed1")),corr(d1,y1-l("pythia-160m"))])
    print(f"[{name}] n={m.sum()}: "+" | ".join(out)+f" | clean size-step corr {cc:+.3f}")

import numpy as np
from fc_common import *
m, D = mask()
SMALL=["pythia-70m","pythia-160m"]
def states(runs, exclude=()):
    out=[]
    for run in runs:
        for s in scored_steps(run,"test"):
            L=Lmean(run,s)
            if L<=3.0 and (run,s) not in exclude: out.append((run,s,L))
    return out
cache={}
def YY(r,s):
    if (r,s) not in cache: cache[r,s]=Y(r,s,m)
    return cache[r,s]
def fit(st):
    Ls=np.array([x[2] for x in st]); Ys=np.stack([YY(r,s) for r,s,_ in st])
    X=np.column_stack([np.ones_like(Ls),Ls-Ls.mean()]); c,*_=np.linalg.lstsq(X,Ys,rcond=None); return c,Ls.mean()
targets={"410m":("pythia-410m",YY("pythia-410m",143000),Lmean("pythia-410m",143000)),
         "410m-s1":("pythia-410m-seed1",YY("pythia-410m-seed1",143000),Lmean("pythia-410m-seed1",143000))}
def evaluate(name, st, base, L0=None):
    c,xm=fit(st)
    res=[]
    for tn,(tr,y,Lt) in targets.items():
        f=c[0]+c[1]*(Lt-xm); f=f+(y.mean()-f.mean()); b=base+(y.mean()-base.mean())
        u=b-y; v=b-f
        # forecast's own predicted improvement, relative to its fitted value at the baseline's mean loss
        Lb=L0 if L0 is not None else np.nan
        vown=(c[0]+c[1]*(Lb-xm))-(c[0]+c[1]*(Lt-xm)) if L0 is not None else None
        lam=(u*v).sum()/(v*v).sum()
        res.append((tn, skill(f,base,y), corr(v,u), lam, corr(vown,u) if vown is not None else np.nan))
    # lambda chosen on the other target, applied to this one
    out=[]
    for i,(tn,sk,cr,lam,co) in enumerate(res):
        other=res[1-i][3]; tr,y,Lt=targets[tn]
        c_,xm_=c,xm; f=c[0]+c[1]*(Lt-xm); f=f+(y.mean()-f.mean()); b=base+(y.mean()-base.mean())
        out.append(f"{tn}: skill {sk:+.3f} corr(b-f,b-y) {cr:+.3f} shrunk(lam from other run {other:.2f}) skill {skill(b-other*(b-f),base,y):+.3f} corr(own slope-impr, b-y) {co:+.3f}")
    print(f"[{name}] n_states={len(st)}\n   "+"\n   ".join(out))
o,s1="pythia-160m","pythia-160m-seed1"
base=(YY(o,100000)+YY(s1,100000))/2
L0=np.mean([Lmean(o,100000),Lmean(s1,100000)])
allruns=["pythia-70m","pythia-70m-seed1","pythia-160m","pythia-160m-seed1"]
evaluate("frozen design", states(allruns), base, L0)
slump={("pythia-160m",143000),("pythia-160m-seed1",143000),("pythia-70m",100000),("pythia-70m",143000)}
evaluate("without slump checkpoints", states(allruns, slump), base, L0)
evaluate("only 160m states", states(["pythia-160m","pythia-160m-seed1"]), base, L0)
evaluate("only steps>=16k", [x for x in states(allruns) if x[1]>=16000], base, L0)
# cross-run: fit on original runs, baseline from seed1 run; and vice versa
evaluate("fit orig runs, base seed1@100k", states(["pythia-70m","pythia-160m"]), YY(s1,100000), Lmean(s1,100000))
evaluate("fit seed1 runs, base orig@100k", states(["pythia-70m-seed1","pythia-160m-seed1"]), YY(o,100000), Lmean(o,100000))
# stronger baseline: average of 160m late checkpoints (64k,100k,143k) both runs
bl=np.mean([YY(r,s) for r in [o,s1] for s in [64000,100000,143000]],0)
evaluate("frozen fit, baseline = 160m late average (6 states)", states(allruns), bl, L0)

import numpy as np, os
from fc_common import *
m, D = mask()
print('tokens in mask', m.sum())
SMALL = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]
states=[]
for n in SMALL:
    for run in [n, n + "-seed1"]:
        for s in scored_steps(run, "test"):
            L = Lmean(run, s)
            if L <= 3.0: states.append((run, s, L))
for x in states: print(x)
Ls=np.array([x[2] for x in states]); Ys=np.stack([Y(r,s,m) for r,s,_ in states])
X=np.column_stack([np.ones_like(Ls), Ls-Ls.mean()]); coef,*_=np.linalg.lstsq(X,Ys,rcond=None)
base=np.mean([Y(r,100000,m) for r in ["pythia-160m","pythia-160m-seed1"]],0)
for t in ["pythia-410m","pythia-410m-seed1"]:
    y=Y(t,143000,m); Lt=Lmean(t,143000)
    f=coef[0]+coef[1]*(Lt-Ls.mean()); f=f+(y.mean()-f.mean()); b=base+(y.mean()-base.mean())
    u=b-y; v=b-f
    lam=(u*v).sum()/(v*v).sum()
    print(t,'Lt %.3f'%Lt,'skill %.3f'%skill(f,base,y),'corr(b-f,b-y) %.3f'%corr(v,u),'optimal shrink lam %.3f -> skill %.3f'%(lam, skill(b-lam*v,base,y)),
          '| rms(v) %.3f rms(u) %.3f'%(np.sqrt((v**2).mean()),np.sqrt((u**2).mean())))
    print('   Lt - mean(Ls) = %.3f; extrapolation beyond min state by %.3f'%(Lt-Ls.mean(), Ls.min()-Lt))
np.save('/home/claude/review2_scratch/coef_main.npy', coef)

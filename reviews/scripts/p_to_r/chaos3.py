import json, numpy as np, itertools
from scipy.stats import spearmanr
D='/home/claude/belief-budget/results/chaos_loss'
L=lambda d,m,s,v: np.load(f'{D}/d{d}_m{m}_s{s}_{v}.npy').astype(np.float64)
dis=lambda a,b: float(np.var((a-b).ravel())/2)
seeds=list(range(900,906)); M=[0.5,1,2,4,8]
F={};O={};U={}
for d in [3,8]:
  for m in M:
    b={s:L(d,m,s,'base') for s in seeds}
    F[d,m]=np.array([dis(b[s],L(d,m,s,'flip')) for s in seeds])
    O[d,m]=np.array([dis(b[s],L(d,m,s,'other_data')) for s in seeds])
    U[d,m]={(a,c):dis(b[a],b[c]) for a,c in itertools.combinations(seeds,2)}
rng=np.random.default_rng(0)
for d in [3,8]:
  print('d',d)
  boots={m:[] for m in M}; rhos=[]
  for it in range(4000):
    S=rng.choice(6,6,replace=True)
    vals=[]
    for m in M:
      pairs=[U[d,m][(seeds[min(i,j)],seeds[max(i,j)])] for i in S for j in S if i<j]
      if not pairs: vals.append(np.nan); continue
      r=F[d,m][S].mean()/np.mean(pairs); boots[m].append(r); vals.append(r)
    if not np.isnan(vals).any(): rhos.append(spearmanr(vals,M).correlation)
  for m in M:
    print(f'  x{m}: flip ratio(all pairs)={F[d,m].mean()/np.mean(list(U[d,m].values())):.4f}  95% seed-bootstrap [{np.nanpercentile(boots[m],2.5):.4f}, {np.nanpercentile(boots[m],97.5):.4f}]  od ratio={O[d,m].mean()/np.mean(list(U[d,m].values())):.3f}')
  rhos=np.array(rhos); print(f'  Spearman over rates under seed bootstrap: P(rho>=0.9)={np.mean(rhos>=0.9-1e-9):.2f}, median {np.median(rhos):.2f}, 5th pct {np.percentile(rhos,5):.2f}')
# Absolute disagreement (nats^2) and RMS per-token differences
for d in [3,8]:
  for m in M:
    print(f'd{d} x{m}: abs flip {F[d,m].mean():.2e} (rms diff {np.sqrt(2*F[d,m].mean()):.3f} nats), unrelated {np.mean(list(U[d,m].values())):.2e} (rms {np.sqrt(2*np.mean(list(U[d,m].values()))):.3f}), other_data {O[d,m].mean():.2e}')
# median ratio across seeds (robust to discrete switches)
for d in [3,8]:
  print('d',d,'median-seed flip ratio', [round(float(np.median(F[d,m])/np.mean(list(U[d,m].values()))),4) for m in M])

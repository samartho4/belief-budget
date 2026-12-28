import sys, json, numpy as np
sys.path.insert(0,'/home/claude/belief-budget')
from beliefbudget import ctrain as CT
from experiments import spec
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
proc = spec.contest(1.0, True)
mod = CT.Model(V=proc.V, T=spec.T, d=1)
shapes = mod.shapes(); offs=[]; n=0
for name,sh in shapes:
    k=int(np.prod(sh)); offs.append((name,n,n+k)); n+=k
print('n params', n, [(a,c-b) for a,b,c in offs])
p0 = mod.init(10600)
for s in range(600,624):
    i = int(np.random.default_rng(s + 55).integers(n))
    blk=[(a,i-b) for a,b,c in offs if b<=i<c][0]
    w = mod.init(10000+s)[i]
    nulls=[k for k in [('hard',1.0),('hard',2.0),('plain',1.0)] if R[(k[0],k[1],s,'base')]['p_md5']==R[(k[0],k[1],s,'flip')]['p_md5']]
    print(s, i, blk, f"{w:.4g}", 'NULL' if nulls else '', nulls)

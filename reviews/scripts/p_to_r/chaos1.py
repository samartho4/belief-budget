import json, numpy as np, itertools, os, sys
sys.path.insert(0,'/home/claude/belief-budget')
D='/home/claude/belief-budget/results/chaos_loss'
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_chaos.jsonl')]
R={(r['d'],r['mult'],r['seed'],r['variant']):r for r in rows}
L=lambda d,m,s,v: np.load(f'{D}/d{d}_m{m}_s{s}_{v}.npy').astype(np.float64)
dis=lambda a,b: float(np.var((a-b).ravel())/2)
seeds=range(900,906)
for d in [3,8]:
  for m in [0.5,1,2,4,8]:
    base={s:L(d,m,s,'base') for s in seeds}
    nb=[dis(base[a],base[b]) for a,b in zip(list(seeds)[:-1],list(seeds)[1:])]
    allp=[dis(base[a],base[b]) for a,b in itertools.combinations(seeds,2)]
    fl=[dis(base[s],L(d,m,s,'flip')) for s in seeds]
    od=[dis(base[s],L(d,m,s,'other_data')) for s in seeds]
    nulls=sum(R[(d,m,s,'base')]['p_md5']==R[(d,m,s,'flip')]['p_md5'] for s in seeds)
    print(f"d={d} x{m}: unrel nb mean {np.mean(nb):.4f} all15 mean {np.mean(allp):.4f} [min {min(allp):.4f} max {max(allp):.4f}] | flip ratio nb {np.mean(fl)/np.mean(nb):.4f} all {np.mean(fl)/np.mean(allp):.4f} | od ratio nb {np.mean(od)/np.mean(nb):.3f} all {np.mean(od)/np.mean(allp):.3f} | null flips {nulls}")
    print('     per-seed flip dis:', ' '.join(f'{x:.2e}' for x in fl))
    print('     per-seed od   dis:', ' '.join(f'{x:.2e}' for x in od))

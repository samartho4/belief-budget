import json, numpy as np, collections
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
print(len(rows), collections.Counter((r['kind'],r['r'],r['variant']) for r in rows))
def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5: return "slow"
    if fast > 0.5 and slow <= 0.5: return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
conds=[('hard',1.0),('hard',2.0),('plain',1.0)]
seeds=range(600,624)
for k,rr in conds:
    print('\n=== ',k,rr)
    for v in ['base','flip','other_data','other_init']:
        fin=np.array([R[(k,rr,s,v)]['final'] for s in seeds])
        cats=collections.Counter(kept(f) for f in fin)
        # margin: distance of the kept retention and the dropped retention from 0.5
        print(v, dict(cats), 'fast ret range', fin[:,0].min().round(4), fin[:,0].max().round(4),
              'slow ret range', fin[:,1].min().round(4), fin[:,1].max().round(4))
        # values within 0.3..0.7
        mid=[(s,f.round(3).tolist()) for s,f in zip(seeds,fin) if ((0.2<f)&(f<0.8)).any()]
        if mid: print('   intermediate (0.2-0.8):', mid)

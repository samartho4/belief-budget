import json, numpy as np, collections
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
conds=[('hard',1.0),('hard',2.0),('plain',1.0)]
seeds=range(600,624)
def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5: return "slow"
    if fast > 0.5 and slow <= 0.5: return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"
for k,rr in conds:
    print('\n===',k,rr)
    for v in ['flip','other_data','other_init']:
        d=np.array([np.abs(np.array(R[(k,rr,s,'base')]['final'])-np.array(R[(k,rr,s,v)]['final'])).max() for s in seeds])
        same=[kept(R[(k,rr,s,'base')]['final'])==kept(R[(k,rr,s,v)]['final']) for s in seeds]
        dd=d[np.array(same)]
        print(f"{v:10s} max|dret| among agreeing seeds: median {np.median(dd):.2e} max {dd.max():.2e}; md5 same as base: {sum(R[(k,rr,s,'base')]['p_md5']==R[(k,rr,s,v)]['p_md5'] for s in seeds)}")
    # replay
    print('replay md5 identical:', [R[(k,rr,s,'base')]['p_md5']==R[(k,rr,s,'replay')]['p_md5'] for s in range(600,604)])
    # per-step flip retention diffs
    for v in ['flip','other_data']:
        per=[]
        for i,m in enumerate([250,500,1000,2000,4000,7000]):
            per.append(np.median([np.abs(np.array(R[(k,rr,s,'base')]['hist'][i]['retention'])-np.array(R[(k,rr,s,v)]['hist'][i]['retention'])).max() for s in seeds]))
        print(v,'median max|dret| by step', ['%.1e'%x for x in per])

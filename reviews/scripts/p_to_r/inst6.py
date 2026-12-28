import json, numpy as np
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
conds=[('hard',1.0),('hard',2.0),('plain',1.0)]
for s in range(600,624):
    out=[]
    for k,rr in conds:
        mx=max(np.abs(np.array(R[(k,rr,s,'base')]['hist'][i]['retention'])-np.array(R[(k,rr,s,'flip')]['hist'][i]['retention'])).max() for i in range(6))
        out.append(f"{mx:.1e}")
    print(s, out)

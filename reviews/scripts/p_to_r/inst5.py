import json, numpy as np
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
conds=[('hard',1.0),('hard',2.0),('plain',1.0)]
def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5: return "slow"
    if fast > 0.5 and slow <= 0.5: return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"
for s in range(600,624):
    print(s, [kept(R[(k,r,s,'base')]['final'])[0] for k,r in conds], [kept(R[(k,r,s,'other_init')]['final'])[0] for k,r in conds])

import json, numpy as np
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
kept_min=1; drop_max=-1
for r in rows:
    f=np.array(r['final']); kept_min=min(kept_min,f.max()); drop_max=max(drop_max,f.min())
print('over all 300 runs: smallest retention of the kept belief %.3f, largest retention of the dropped belief %.4f'%(kept_min,drop_max))

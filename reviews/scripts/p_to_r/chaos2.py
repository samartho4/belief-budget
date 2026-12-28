import json, numpy as np
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_chaos.jsonl')]
R={(r['d'],r['mult'],r['seed'],r['variant']):r for r in rows}
seeds=range(900,906)
def pat(ret): return ''.join('1' if x>0.5 else '0' for x in ret)
for d in [3]:
  for m in [0.5,1,2,4,8]:
    print(f'd={d} x{m}')
    for s in seeds:
        print('  ',s, ' '.join(f"{v}:{pat(R[(d,m,s,v)]['retention'])} [{', '.join('%.2f'%x for x in R[(d,m,s,v)]['retention'])}]" for v in ['base','flip','other_data']))

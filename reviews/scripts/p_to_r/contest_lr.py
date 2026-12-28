"""Scratch check (review): does 'the starting weights alone decide' hold in the hard contest at higher peak learning rates?
Same set-up as experiments/instability.py (hard contest, r = 1, d = 1, 7000 steps, seeds 600-623), peak rate x4 and x8."""
import sys, os, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/claude/belief-budget')
from beliefbudget import ctrain as CT
from experiments import spec
OUT='/home/claude/review2_scratch/contest_lr/runs.jsonl'
def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5: return "slow"
    if fast > 0.5 and slow <= 0.5: return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"
def one(job):
    mult, seed, variant = job
    proc=spec.contest(1.0, True); mod=CT.Model(V=proc.V,T=spec.T,d=1)
    tr=CT.Trainer(mod,CT.Opt(steps=7000, lr=5e-3*mult),proc,seed,1.0)
    if variant=='flip':
        i=int(np.random.default_rng(seed+55).integers(tr.p.size)); tr.p.view(np.uint32)[i]^=np.uint32(1)
    elif variant=='other_data':
        tr.rs=np.random.SeedSequence([seed+1000,987]).generate_state(4,np.uint64)
    try:
        tr.run(7000); ok=True
    except FloatingPointError:
        ok=False
    out=dict(mult=mult,seed=seed,variant=variant,ok=ok)
    if ok:
        ev=CT.Evaluator(proc,spec.T,B=1024,seed=12345); sc=ev.model(tr); out.update(final=sc['retention'],kept=kept(sc['retention']))
    return out
if __name__=='__main__':
    done=set()
    if os.path.exists(OUT):
        for l in open(OUT): x=json.loads(l); done.add((x['mult'],x['seed'],x['variant']))
    jobs=[(m,s,v) for m in [8,4] for s in range(600,624) for v in ['base','flip','other_data'] if (m,s,v) not in done]
    print(len(jobs),'jobs',flush=True)
    with Pool(2) as p, open(OUT,'a') as f:
        for r in p.imap_unordered(one,jobs): f.write(json.dumps(r)+'\n'); f.flush()
    print('done',flush=True)

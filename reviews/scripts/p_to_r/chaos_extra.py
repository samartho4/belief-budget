"""Scratch check (review): is the one-bit sensitivity set by the peak rate, by lr-time (rate x steps), or by gradient noise (rate / batch)?
Same model, process, seeds and flip as experiments/chaos.py; d = 8 only."""
import sys, os, json, time, hashlib
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/home/claude/belief-budget')
from beliefbudget import ctrain as CT
from experiments import spec
OUT='/home/claude/review2_scratch/chaos_extra'
SEEDS=list(range(900,906))
CONDS={'x1_40k':dict(mult=1,steps=40000,B=64), 'x8_B512':dict(mult=8,steps=5000,B=512)}
def one(job):
    cond, seed, variant = job
    c=CONDS[cond]; t0=time.time()
    proc=spec.plain_set()[0]; mod=CT.Model(V=proc.V,T=spec.T,d=8)
    opt=CT.Opt(steps=c['steps'], lr=5e-3*c['mult'], B=c['B'])
    tr=CT.Trainer(mod,opt,proc,seed,1.0)
    if variant=='flip':
        i=int(np.random.default_rng(seed+55).integers(tr.p.size)); tr.p.view(np.uint32)[i]^=np.uint32(1)
    tr.run(c['steps'])
    ev=CT.Evaluator(proc,spec.T,B=1024,seed=12345)
    q=CT.forward(mod,tr.p,ev.tok_in)["probs"]
    loss=-np.log(np.take_along_axis(q,ev.tok[...,None],-1)[...,0].astype(np.float64)+1e-12)
    np.save(f'{OUT}/{cond}_s{seed}_{variant}.npy',loss.astype(np.float32))
    return dict(cond=cond,seed=seed,variant=variant,mean_loss=float(loss.mean()),md5=hashlib.md5(tr.p.tobytes()).hexdigest(),sec=round(time.time()-t0,1))
if __name__=='__main__':
    jobs=[(c,s,v) for c in CONDS for s in SEEDS for v in ['base','flip'] if not os.path.exists(f'{OUT}/{c}_s{s}_{v}.npy')]
    print(len(jobs),'jobs',flush=True)
    with Pool(2) as p:
        for r in p.imap_unordered(one,jobs): print(json.dumps(r),flush=True)

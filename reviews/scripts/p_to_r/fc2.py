import numpy as np
from fc_common import *
m, D = mask()
y0=Y("pythia-410m",143000,m); y1=Y("pythia-410m-seed1",143000,m)
A={}
for r in ["pythia-160m","pythia-160m-seed1"]:
    for s in [4000,8000,16000,32000,64000,100000,143000]: A[r,s]=Y(r,s,m)
for r in ["pythia-70m","pythia-70m-seed1"]:
    for s in [16000,32000,64000,100000,143000]: A[r,s]=Y(r,s,m)
o,s1="pythia-160m","pythia-160m-seed1"
base=(A[o,100000]+A[s1,100000])/2
print("== As in forecast_explore.py (shared 160m@100k in both terms)")
x=((A[o,100000]-A[o,16000])+(A[s1,100000]-A[s1,16000]))/2
print(" 160m 16k->100k change vs (410m - base): corr(change, y-base) orig %.3f seed1 %.3f"%(corr(x,y0-base),corr(x,y1-base)))
xs=((A[o,100000]-A["pythia-70m",64000])+(A[s1,100000]-A["pythia-70m-seed1",64000]))/2
print(" 70m64k->160m100k vs (410m - base): %.3f %.3f"%(corr(xs,y0-base),corr(xs,y1-base)))
print("== Cross-run: direction from one 160m run, baseline from the other (no shared checkpoint)")
for ra,rb in [(o,s1),(s1,o)]:
    xa=A[ra,100000]-A[ra,16000]
    for yn,yy in [("410m",y0),("410m-s1",y1)]:
        print(f"  dir {ra.split('-',1)[1]} 16k->100k, base {rb.split('-',1)[1]}@100k, target {yn}: corr {corr(xa,yy-A[rb,100000]):+.3f}")
print("== Same, but direction and baseline from different checkpoints of the same run (16k->64k vs base 100k)")
for r in [o,s1]:
    xa=A[r,64000]-A[r,16000]
    print(f"  {r}: 16k->64k vs (410m - {r}@100k): {corr(xa,y0-A[r,100000]):+.3f} ; vs (410m - other run@100k): {corr(xa,y0-A[s1 if r==o else o,100000]):+.3f}")
print("== Size step, cross-run")
for ra,rb,r70 in [(o,s1,"pythia-70m"),(s1,o,"pythia-70m-seed1")]:
    xa=A[ra,100000]-A[r70,64000]
    print(f"  dir {r70}64k->{ra}100k, base other 160m@100k: corr with 410m gains {corr(xa,y0-A[rb,100000]):+.3f} / seed1 {corr(xa,y1-A[rb,100000]):+.3f}")
# averaged late states: 160m avg of 64k,100k,143k for each run; 70m avg same
late=lambda r,ss: np.mean([A[r,s] for s in ss],0)
print("== Averages of late checkpoints (64k,100k,143k), cross-run")
for ra,rb,r70 in [(o,s1,"pythia-70m"),(s1,o,"pythia-70m-seed1")]:
    xa=late(ra,[64000,100000,143000])-late(r70,[64000,100000,143000])
    bb=late(rb,[64000,100000,143000])
    print(f"  size step from {ra}: corr {corr(xa,y0-bb):+.3f} / {corr(xa,y1-bb):+.3f}")
    xe=late(ra,[64000,100000,143000])-late(ra,[8000,16000]) if False else late(ra,[64000,100000,143000])-np.mean([A[ra,8000],A[ra,16000]],0)
    print(f"  own training (8k,16k)->(64k..143k) from {ra}: corr {corr(xe,y0-bb):+.3f} / {corr(xe,y1-bb):+.3f}")

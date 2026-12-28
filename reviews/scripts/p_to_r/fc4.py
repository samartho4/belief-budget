import numpy as np
from fc_common import *
m, D = mask()
cache={}
def YY(r,s):
    if (r,s) not in cache: cache[r,s]=Y(r,s,m)
    return cache[r,s]
o,s1,o7,s7="pythia-160m","pythia-160m-seed1","pythia-70m","pythia-70m-seed1"
LATE=[64000,100000,143000]
tg={"410m":(YY("pythia-410m",143000),Lmean("pythia-410m",143000)),"410m-s1":(YY("pythia-410m-seed1",143000),Lmean("pythia-410m-seed1",143000))}
b_frozen=(YY(o,100000)+YY(s1,100000))/2
def avg(r,ss): return np.mean([YY(r,s) for s in ss],0)
def Lavg(r,ss): return np.mean([Lmean(r,s) for s in ss])
def sk(f,base,y): return skill(f,base,y)
print("level-only forecasts vs the frozen baseline (160m@100k both runs):")
lvl=(avg(o,LATE)+avg(s1,LATE))/2
for tn,(y,Lt) in tg.items():
    print(f"  {tn}: 160m late average (64k,100k,143k; both runs) skill vs frozen baseline {sk(lvl,b_frozen,y):+.3f}")
print("\nAlt 1: level = 160m late average (both runs); direction = 70m->160m size step (late averages); amplitude from mean losses; reliability shrink from the two runs")
d_o=avg(o,LATE)-avg(o7,LATE); d_s=avg(s1,LATE)-avg(s7,LATE)
dL_o=Lavg(o,LATE)-Lavg(o7,LATE); dL_s=Lavg(s1,LATE)-Lavg(s7,LATE)
g_o=d_o/dL_o; g_s=d_s/dL_s   # per-token change per nat of mean loss
g=(g_o+g_s)/2
rel=np.cov(g_o,g_s)[0,1]/np.var(g)   # share of the averaged direction's variance that both runs share
print(f"  dL per size step: orig {dL_o:.3f}, seed1 {dL_s:.3f}; corr(dir orig, dir seed1) {corr(g_o,g_s):.3f}; reliability of averaged direction {rel:.3f}")
L_lvl=(Lavg(o,LATE)+Lavg(s1,LATE))/2
for tn,(y,Lt) in tg.items():
    for name,k in [("no shrink",1.0),("reliability shrink",rel)]:
        f=lvl+k*g*(Lt-L_lvl)
        print(f"  {tn} {name}: skill vs frozen baseline {sk(f,b_frozen,y):+.3f}; vs level-only {sk(f,lvl,y):+.3f}")
print("\nAlt 2: cross-run (direction from one run pair, level from the other run) -- no shared noise at all")
for (ra,ra7),(rb) in [((o,o7),s1),((s1,s7),o)]:
    gA=(avg(ra,LATE)-avg(ra7,LATE))/(Lavg(ra,LATE)-Lavg(ra7,LATE))
    lv=avg(rb,LATE); Lb=Lavg(rb,LATE)
    for tn,(y,Lt) in tg.items():
        u=lv-y; v=-gA*(Lt-Lb)
        lam=(u*v).sum()/(v*v).sum()
        print(f"  dir {ra}, level {rb}, {tn}: corr(dir-impr, actual impr over level) {corr(v,u):+.3f}; unshrunk skill vs level {sk(lv+gA*(Lt-Lb),lv,y):+.3f}; best-amplitude skill {sk(lv-lam*v,lv,y):+.3f} (lam {lam:.2f})")
print("\nAlt 3: the 160m's own training direction (8k,16k -> late), both runs, reliability-shrunk, level = 160m late average")
e_o=(avg(o,LATE)-avg(o,[8000,16000]))/(Lavg(o,LATE)-Lavg(o,[8000,16000])); e_s=(avg(s1,LATE)-avg(s1,[8000,16000]))/(Lavg(s1,LATE)-Lavg(s1,[8000,16000]))
e=(e_o+e_s)/2; rel_e=np.cov(e_o,e_s)[0,1]/np.var(e)
print(f"  corr(own dir orig, own dir seed1) {corr(e_o,e_s):.3f}; reliability {rel_e:.3f}")
for tn,(y,Lt) in tg.items():
    for name,k in [("no shrink",1.0),("reliability shrink",rel_e)]:
        f=lvl+k*e*(Lt-L_lvl)
        print(f"  {tn} {name}: skill vs frozen baseline {sk(f,b_frozen,y):+.3f}; vs level-only {sk(f,lvl,y):+.3f}; corr(dir, lvl-y) {corr(-e*(Lt-L_lvl), lvl-y):+.3f}")

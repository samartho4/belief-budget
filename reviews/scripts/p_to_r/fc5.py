import numpy as np
from fc_common import *
m, D = mask()
cache={}
def YY(r,s):
    if (r,s) not in cache: cache[r,s]=Y(r,s,m)
    return cache[r,s]
avg=lambda r,ss: np.mean([YY(r,s) for s in ss],0)
LATE=[64000,100000,143000]
o,s1,o7,s7="pythia-160m","pythia-160m-seed1","pythia-70m","pythia-70m-seed1"
y0=YY("pythia-410m",143000); y1=YY("pythia-410m-seed1",143000)
for lab,ss in [("single ckpt 100k (70m 64k)",None),("late avg",LATE)]:
    if ss is None:
        l160o,l160s,l70o,l70s=YY(o,100000),YY(s1,100000),YY(o7,64000),YY(s7,64000)
    else:
        l160o,l160s,l70o,l70s=avg(o,ss),avg(s1,ss),avg(o7,ss),avg(s7,ss)
    d0=l160o-l70o; d1=l160s-l70s             # size step, two independent run pairs (negative = improvement)
    u0=y0-l160s; u1=y1-l160o                 # 410m further change over an independent 160m run
    u0b=y0-l160o; u1b=y1-l160s
    r_d=corr(d0,d1); r_u=corr(y0-l160o, y1-l160s)
    c_clean=np.mean([corr(d0,y0-l160s),corr(d0,y1-l160s),corr(d1,y0-l160o),corr(d1,y1-l160o)])
    c_shared=np.mean([corr(d0,y0-l160o),corr(d1,y1-l160s)])
    print(f"[{lab}] reliability of size step corr(d_orig,d_seed1)={r_d:.3f}; reproducibility of 410m gain over 160m corr(u_orig,u_seed1)={r_u:.3f}")
    print(f"     size step vs further 410m change: shared-160m-term corr {c_shared:+.3f}; clean (no shared run) corr {c_clean:+.3f}; disattenuated {c_clean/np.sqrt(r_d*r_u):+.3f}")
# 160m own late training, single checkpoints as in forecast_explore
e0=YY(o,100000)-YY(o,16000); e1=YY(s1,100000)-YY(s1,16000)
r_e=corr(e0,e1)
c_clean=np.mean([corr(e0,y0-YY(s1,100000)),corr(e0,y1-YY(s1,100000)),corr(e1,y0-YY(o,100000)),corr(e1,y1-YY(o,100000))])
r_u=corr(y0-YY(o,100000), y1-YY(s1,100000))
print(f"[160m own 16k->100k] reliability {r_e:.3f}; clean corr {c_clean:+.3f}; reproducibility of gain {r_u:.3f}; disattenuated {c_clean/np.sqrt(r_e*r_u):+.3f}")
# ceiling: skill of a perfect forecast of the systematic 410m given run noise
b=(YY(o,100000)+YY(s1,100000))/2
for y,yo in [(y0,y1),(y1,y0)]:
    bb=b+(y.mean()-b.mean()); yy=yo+(y.mean()-yo.mean())
    sk_other=1-((yy-y)**2).sum()/((bb-y)**2).sum()
    print(f"other-run skill {sk_other:.3f} -> implied skill of a perfect systematic forecast ~ {1-(1-sk_other)/2:.3f}")

import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4
D,_=P4.setup(); cap=20.0
for k in ["traj","traj2"]: D[k]=np.minimum(D[k],cap)
m=D["m"]&(D["doc"]!=37)
st0=list(D["steps"]); st1=list(D["steps2"])
def interp(traj, steps, a, c, b):
    """state at step b predicted by interpolating a and c at b's mean loss (as learned_first does)"""
    A,C,Bt=traj[steps.index(a)],traj[steps.index(c)],traj[steps.index(b)]
    lam=(A.mean()-Bt.mean())/(A.mean()-C.mean())
    return (1-lam)*A+lam*C, Bt
for a,b,c in [(1000,2000,3000),(2000,3000,4000),(6000,7000,8000),(4000,6000,8000)]:
    p0,t0=interp(D["traj"],st0,a,c,b); p1,t1=interp(D["traj2"],st1,a,c,b)
    e0,e1=(p0-t0)[m],(p1-t1)[m]
    cov,_,_=P4.wstats(e0,e1,np.ones(m.sum()))
    print(f"interpolate {a}&{c} -> {b}: mean sq error path0 {np.mean(e0**2):.3f} path1 {np.mean(e1**2):.3f}; SHARED (systematic) interpolation error variance {cov:.3f} nats^2")
print("for scale: systematic departure (nats^2) 14m 0.355, 31m 0.194, 70m 0.144, 160m 0.071")

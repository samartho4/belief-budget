import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4, rules as R
from analyse import load_loss
from common import TEST_MODELS
D,_=P4.setup(); cap=20.0
for k in ["traj","traj2","ref_final","ref2_final"]: D[k]=np.minimum(D[k],cap)
D["m"]=D["m"]&(D["doc"]!=37); m=D["m"]; w=np.ones(len(m))
half_msd=lambda a,b: 0.5*float(np.var((a-b)[m]))
sig_rho=half_msd(D["ref_final"],D["ref2_final"])
print(f"410m final run-to-run noise sigma_rho^2 = {sig_rho:.3f} nats^2")
def nearest(traj, target):
    mm=traj.mean(1); i=int(np.argmin(np.abs(mm-target))); return traj[i]
for n in TEST_MODELS:
    y0=np.minimum(load_loss(n,143000),cap); y1=np.minimum(load_loss(n+"-seed1",143000),cap)
    d=P4.decompose(D,y0,y1,w)
    e0,e1=P4.null_error(D,y0,0),P4.null_error(D,y1,1)
    null=((e0[m]**2).mean()+(e1[m]**2).mean())/2
    lf0,_=R.learned_first(D["traj"],y0.mean(),np.ones_like(y0)); lf1,_=R.learned_first(D["traj2"],y1.mean(),np.ones_like(y1))
    sig_pi=half_msd(lf0,lf1)
    sig_n=half_msd(y0,y1)   # small-model run noise (plus any systematic run difference)
    # decomposition pieces in nats^2
    P=d["path_share"]*null; S=d["systematic_share"]*null; N=d["noise_share"]*null
    # corrected: move baseline noise difference out of path; split noise
    Pc=P-(sig_rho-sig_pi)
    print(f"\n{n}: null {null:.3f}; path {P:.3f} sys {S:.3f} noise {N:.3f} (nats^2)")
    print(f"   small-model run noise ~ {sig_n:.3f}; 410m path noise at matched loss ~ {sig_pi:.3f}; 410m final noise {sig_rho:.3f}; noise part minus (small+path noise) = {N-sig_n-sig_pi:+.3f}")
    print(f"   early share as reported {P/(P+S):.3f}; with the baseline's extra run noise (sig_rho - sig_pi = {sig_rho-sig_pi:+.3f}) removed from 'path': {Pc/(Pc+S):.3f}")
    # nearest single checkpoint instead of interpolation
    q0=((y0-nearest(D["traj"],y0.mean()))[m]**2).mean(); q1=((y1-nearest(D["traj2"],y1.mean()))[m]**2).mean()
    r0=y0-nearest(D["traj"],y0.mean()); r1=y1-nearest(D["traj2"],y1.mean())
    cov,_,_=P4.wstats(r0[m],r1[m],np.ones(m.sum()))
    Pn=null-(q0+q1)/2
    print(f"   with nearest 410m checkpoint (no interpolation): path {Pn/null:.3f} sys {cov/null:.3f} noise {((q0+q1)/2-cov)/null:.3f} early share {Pn/(Pn+cov):.3f}")
    print(f"   noise share split: small-model runs {sig_n/null:.3f}, 410m path {sig_pi/null:.3f} (reported noise share {d['noise_share']:.3f})")

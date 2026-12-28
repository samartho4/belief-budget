import sys, numpy as np
sys.path.insert(0, "/home/claude/belief-budget/pythia")
import phase4 as P4, rules as R
from analyse import load_loss
from common import TEST_MODELS
D0,_=P4.setup()
traj_raw, traj2_raw = D0["traj"].copy(), D0["traj2"].copy()
ref_raw, ref2_raw = D0["ref_final"].copy(), D0["ref2_final"].copy()
m_base = D0["m"] & (D0["doc"]!=37)
print("masked tokens:", m_base.sum(), " steps path0:", list(D0["steps"]), " path1:", list(D0["steps2"]))
def setcap(cap):
    D=dict(D0)
    D["traj"]=np.minimum(traj_raw,cap); D["traj2"]=np.minimum(traj2_raw,cap)
    D["ref_final"]=np.minimum(ref_raw,cap); D["ref2_final"]=np.minimum(ref2_raw,cap)
    D["m"]=m_base
    return D
def shared_share(a,b,m):
    cov,v0,v1=P4.wstats(a[m],b[m],np.ones(m.sum())); return cov/((v0+v1)/2)
for cap in [20.0]:
    D=setcap(cap); m=D["m"]; w=np.ones(len(m))
    print(f"\n=== cap {cap}")
    Y={}
    for n in TEST_MODELS+["pythia-410m"]:
        Y[n]=(np.minimum(load_loss(n,143000),cap),np.minimum(load_loss(n+"-seed1",143000),cap))
    Y["pythia-160m@100k"]=(np.minimum(load_loss("pythia-160m",100000),cap),np.minimum(load_loss("pythia-160m-seed1",100000),cap))
    for n in TEST_MODELS:
        y0,y1=Y[n]; d=P4.decompose(D,y0,y1,w)
        r0,r1=P4.residual(D,y0,0),P4.residual(D,y1,1)
        e0,e1=P4.null_error(D,y0,0),P4.null_error(D,y1,1)
        null=((e0[m]**2).mean()+(e1[m]**2).mean())/2
        mo=((r0[m].mean())*(r1[m].mean()))          # product of mean offsets: systematic mean departure^2
        _,info0=R.learned_first(D["traj"],y0.mean(),np.ones_like(y0)); _,info1=R.learned_first(D["traj2"],y1.mean(),np.ones_like(y1))
        st0=(D["steps"][info0[0]],D["steps"][info0[1]],round(info0[2],2)); st1=(D["steps2"][info1[0]],D["steps2"][info1[1]],round(info1[2],2))
        print(f"{n}: path {d['path_share']:.3f} sys {d['systematic_share']:.3f} noise {d['noise_share']:.3f} early/(early+sys) {d['path_share']/(d['path_share']+d['systematic_share']):.3f} | null {null:.3f} nats^2 | mean residual on mask r0 {r0[m].mean():+.3f} r1 {r1[m].mean():+.3f} -> mean-offset^2/null {mo/null:.3f} | matched 410m steps p0 {st0} p1 {st1}")
    print("\nShared share (cov / mean var) over masked tokens:")
    pairs=[("14m runs",Y["pythia-14m"][0],Y["pythia-14m"][1]),("160m runs",Y["pythia-160m"][0],Y["pythia-160m"][1]),("410m runs",Y["pythia-410m"][0],Y["pythia-410m"][1]),
           ("14m vs 410m",Y["pythia-14m"][0],Y["pythia-410m"][1]),("31m vs 410m",Y["pythia-31m"][0],Y["pythia-410m"][1]),("70m vs 410m",Y["pythia-70m"][0],Y["pythia-410m"][1]),("160m vs 410m",Y["pythia-160m"][0],Y["pythia-410m"][1]),
           ("14m vs 160m",Y["pythia-14m"][0],Y["pythia-160m"][1]),("unigram vs 410m",np.minimum(D["u"],cap),Y["pythia-410m"][0]),
           ("410m step 2000 vs 410m final", np.minimum(load_loss("pythia-410m",2000),cap), Y["pythia-410m"][1])]
    for name,a,b in pairs:
        print(f"   {name:28s} {shared_share(a,b,m):.3f}   corr {np.corrcoef(a[m],b[m])[0,1]:.3f}")
    print("\nVariance of per-token loss over mask:", {n:round(float(Y[n][0][m].var()),2) for n in ["pythia-14m","pythia-160m","pythia-410m"]})

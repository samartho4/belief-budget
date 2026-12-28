import json, numpy as np, collections, itertools
from scipy.stats import hypergeom, binomtest
rows=[json.loads(l) for l in open('/home/claude/belief-budget/results/runs_instability.jsonl')]
R={(r['kind'],r['r'],r['seed'],r['variant']):r for r in rows}
conds=[('hard',1.0),('hard',2.0),('plain',1.0)]
seeds=list(range(600,624))
def kept(ret):
    fast, slow = ret
    if slow > 0.5 and fast <= 0.5: return "slow"
    if fast > 0.5 and slow <= 0.5: return "fast"
    return "both" if (fast > 0.5 and slow > 0.5) else "none"
print("--- ahead at step 250 vs kept at end")
for k,rr in conds:
    for v in ['base','flip','other_data','other_init']:
        ok=0; margins=[]
        for s in seeds:
            h=R[(k,rr,s,v)]['hist']; f,sl=h[0]['retention']
            ahead='slow' if sl>f else 'fast'
            ok+= ahead==kept(R[(k,rr,s,v)]['final'])
            margins.append(abs(sl-f))
        print(k,rr,v,'ahead==kept',ok,'/24  min |slow-fast| at 250: %.3f, median %.3f'%(min(margins),np.median(margins)))
print("--- retention at step 250 for base, sorted")
for k,rr in conds:
    vals=sorted([(round(R[(k,rr,s,'base')]['hist'][0]['retention'][0],3),round(R[(k,rr,s,'base')]['hist'][0]['retention'][1],3),kept(R[(k,rr,s,'base')]['final'])) for s in seeds], key=lambda x:x[1]-x[0])
    print(k,rr,vals[:6],'...')
print("--- chance computations")
for k,rr in conds:
    b=[kept(R[(k,rr,s,'base')]['final']) for s in seeds]
    o=[kept(R[(k,rr,s,'other_init')]['final']) for s in seeds]
    pb=collections.Counter(b); po=collections.Counter(o)
    ch_base=sum((c/24)**2 for c in pb.values())
    ch_both=sum(pb[c]/24*po[c]/24 for c in pb)
    agree=np.mean([x==y for x,y in zip(b,o)])
    # permutation: agreement of base(s) with other_init(s') s!=s'
    perm=np.mean([b[i]==o[j] for i in range(24) for j in range(24) if i!=j])
    # hypergeometric p of agreement given marginals (two categories)
    nfb=pb['fast']; nfo=po['fast']
    rv=hypergeom(24,nfb,nfo)
    # agreement = x + (24 - nfb - nfo + x) where x = both fast
    xs=np.arange(0,25); ag=[x+(24-nfb-nfo+x) for x in xs]
    obs=int(round(agree*24))
    p_le=sum(rv.pmf(x) for x,a in zip(xs,ag) if a<=obs); p_ge=sum(rv.pmf(x) for x,a in zip(xs,ag) if a>=obs)
    ci=binomtest(obs,24).proportion_ci(0.95)
    print(k,rr,'base',dict(pb),'other_init',dict(po),'agree %.3f'%agree,'chance(base split) %.3f'%ch_base,'chance(both marginals) %.3f'%ch_both,'perm %.3f'%perm,
          'P(agree<=obs) %.3f P(agree>=obs) %.3f'%(p_le,p_ge),'95%% CI [%.2f, %.2f]'%(ci.low,ci.high))
print("--- seeds identical across conditions")
for v in ['base','other_init']:
    same=sum(len({kept(R[(k,rr,s,v)]['final']) for k,rr in conds})==1 for s in seeds)
    print(v,'identical in all 3 conditions:',same,'/24')
b={c:[kept(R[(c[0],c[1],s,'base')]['final']) for s in seeds] for c in conds}
for c1,c2 in itertools.combinations(conds,2):
    print(c1,c2,'base agreement', np.mean([x==y for x,y in zip(b[c1],b[c2])]))
# expected identical-in-all-three under independence
ps=[collections.Counter(b[c]) for c in conds]
print('expected all-3-same under independence', 24*sum(np.prod([p[k]/24 for p in ps]) for k in ['fast','slow']))

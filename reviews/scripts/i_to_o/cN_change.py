from rl import *
frag = np.load("frag.npy")
o, s1, ws1 = "pythia-160m", "pythia-160m-seed1", "pythia-160m-weight-seed1"
base = m & (doc != 37)
for a_, b_ in [(64000, 100000), (100000, FINAL)]:
    ch = {r: loss(r, b_) - loss(r, a_) for r in [o, s1, ws1]}
    for lab, mk, clip in [("frozen-N (doc37 out)", base, None), ("+ outlier token out", base & (np.arange(len(m)) != 97495), None),
                          ("+ byte fragments out", base & ~frag, None), ("losses clipped at 20", base, 20)]:
        if clip:
            ch2 = {r: np.minimum(loss(r, b_), clip) - np.minimum(loss(r, a_), clip) for r in ch}
        else:
            ch2 = ch
        print(f"{a_//1000}k->{b_//1000}k [{lab:22s}] corr of changes: orig~ws1 {corr(ch2[o][mk], ch2[ws1][mk]):.3f}  orig~s1 {corr(ch2[o][mk], ch2[s1][mk]):.3f}  ws1~s1 {corr(ch2[ws1][mk], ch2[s1][mk]):.3f}")

from rl import *
import glob
from tokenizers import Tokenizer
tk = Tokenizer.from_file(glob.glob("/home/claude/hf_cache/tok/**/tokenizer.json", recursive=True)[0])
vt = {}
frag = np.array([("\ufffd" in vt.setdefault(int(t), tk.decode([int(t)]))) for t in tgt])
np.save("frag.npy", frag)
print("byte-fragment targets:", frag.sum(), "in mask", (frag & m).sum(), "docs", np.unique(doc[frag & m], return_counts=True))
T0 = np.stack([loss("pythia-410m", s) for s in steps("pythia-410m")])
T1 = np.stack([loss("pythia-410m-seed1", s) for s in steps("pythia-410m-seed1")])
def lf(traj, target):
    mm = traj.mean(1)
    for a in range(len(mm) - 1):
        if mm[a] > target >= mm[a + 1]:
            lam = (mm[a] - target) / (mm[a] - mm[a + 1]); return (1 - lam) * traj[a] + lam * traj[a + 1]
for n in ["pythia-70m", "pythia-160m"]:
    out = []
    for s in [4000, 64000, 100000, FINAL]:
        y0, y1 = loss(n, s), loss(n + "-seed1", s)
        r0, r1 = y0 - lf(T0, y0.mean()), y1 - lf(T1, y1.mean())
        row = []
        for lab, mk in [("frozen", m), ("no frag", m & ~frag), ("no frag/doc37", m & ~frag & (doc != 37)), ("no doc75/37", m & (doc != 75) & (doc != 37))]:
            a, b = r0[mk] - r0[mk].mean(), r1[mk] - r1[mk].mean()
            row.append(f"{lab} {np.mean(a * b):.3f}")
        out.append(f"{s//1000}k: " + ", ".join(row))
    print(n); [print("   ", o) for o in out]
for n in ["pythia-160m", "pythia-160m-seed1", "pythia-160m-weight-seed1", "pythia-70m", "pythia-70m-seed1", "pythia-14m-seed1"]:
    print(f"{n:26s} mean loss on byte fragments (masked) by step:", {s: round(float(loss(n, s)[frag & m].mean()), 2) for s in steps(n) if s >= 64000})

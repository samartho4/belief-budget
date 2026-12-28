from rl import *
import json
meta = json.load(open(R + "/text_meta.json"))
sel = doc == 75
print("doc 75:", sel.sum(), "tokens; domain", meta["domains"][int(np.bincount(domain[sel]).argmax())], "; seqs", np.unique(seq[sel]), "; in mask", (m & sel).sum())
for n in ["pythia-160m", "pythia-160m-seed1"]:
    for s in [64000, 100000, FINAL]:
        y = loss(n, s)
        print(f"  {n:18s} {s:>6}: doc75 mean (masked) {y[m & sel].mean():.3f}  others {y[m & ~sel].mean():.3f}  #tokens>15 in doc75 {(y[sel] > 15).sum()}")
y4 = loss("pythia-410m", FINAL)
print("  410m final doc75 mean (masked)", round(float(y4[m & sel].mean()), 3))
# try to decode a few tokens if tokenizer available
import glob
p = glob.glob("/home/claude/hf_cache/tok/**/tokenizer.json", recursive=True)
if p:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(p[0])
    i = np.flatnonzero(sel)
    print("  text start:", repr(tk.decode([int(t) for t in tgt[i[:60]]]))[:300])
    j = 97495
    print("  around the 308-nat token:", repr(tk.decode([int(t) for t in tgt[j - 15:j]])), "->", repr(tk.decode([int(tgt[j])])))

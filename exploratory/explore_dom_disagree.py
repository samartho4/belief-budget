# Exploratory: where (by Pile domain) do two runs disagree most, per token?
import sys; sys.path.insert(0, "/home/claude/belief-budget/pythia")
import numpy as np, json
from analyse import load_loss, build
D = build()
names = json.load(open("/home/claude/belief-budget/results/pythia/text_meta.json"))["domains"]
keep = D["doc"] != 37
dom = D["domain"]
rows = []
for n in ["pythia-14m", "pythia-31m", "pythia-410m"]:
    d = load_loss(n, 143000) - load_loss(n + "-seed1", 143000)
    d = d - d[keep].mean()
    rows.append({k: float(np.mean(d[keep & (dom == k)] ** 2) / 2) for k in sorted(set(dom[keep].tolist()))})
print(f"{'domain':20s} {'tokens':>7} {'docs':>4}  14m    31m    410m   (per-token disagreement)")
for k in sorted(set(dom[keep].tolist())):
    g = keep & (dom == k)
    print(f"{names[k][:20]:20s} {int(g.sum()):7d} {len(set(D['doc'][g].tolist())):4d}  " + "  ".join(f"{r[k]:.3f}" for r in rows))

from rl import *
base = m & (doc != 37)
KINDS = ["name", "piece", "word", "number", "symbol", "function", "copy"]
ext = {"pythia-14m": ref_final, "pythia-31m": ref_final, "pythia-70m": ref_final, "pythia-160m": ref_final,
       "pythia-410m": loss("pythia-160m-seed2", FINAL)}   # external difficulty: 410m final (for 410m pair: an unrelated 160m run)
for n in ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]:
    ya, yb = loss(n, FINAL), loss(n + "-seed1", FINAL)
    d = (ya - yb)
    x = d[base] - d[base].mean()
    sq = x ** 2 / 2
    k = kinds[base]
    diff = ext[n][base]
    dec = np.digitize(diff, np.quantile(diff, np.linspace(0, 1, 11)[1:-1]))
    raw = {kk: sq[k == kk].mean() for kk in KINDS}
    # within-difficulty-decile comparison: reweight each kind to the decile distribution of function words
    def matched(kk, ref="function"):
        w = np.bincount(dec[k == ref], minlength=10) / (k == ref).sum()
        mk = np.array([sq[(k == kk) & (dec == j)].mean() if ((k == kk) & (dec == j)).sum() >= 30 else np.nan for j in range(10)])
        ok = ~np.isnan(mk)
        return float((w[ok] * mk[ok]).sum() / w[ok].sum())
    # also: regression of sq on kind dummies + decile fixed effects
    X = np.concatenate([np.stack([(k == kk).astype(float) for kk in KINDS], 1), np.stack([(dec == j).astype(float) for j in range(1, 10)], 1)], 1)
    b = np.linalg.lstsq(X, sq, rcond=None)[0]
    print(f"\n{n}: raw per-token disagreement by kind:", " ".join(f"{kk} {raw[kk]:.2f}" for kk in KINDS))
    print(f"   ratio to function words, raw:          ", " ".join(f"{kk} {raw[kk] / raw['function']:.1f}" for kk in KINDS))
    print(f"   ratio, difficulty-matched to function: ", " ".join(f"{kk} {matched(kk) / raw['function']:.1f}" for kk in KINDS))
    print(f"   mean external difficulty (loss) by kind:", " ".join(f"{kk} {diff[k == kk].mean():.2f}" for kk in KINDS))
    # within kind, how does disagreement scale with difficulty? slope of sq on difficulty overall
    print(f"   disagreement by difficulty decile (all kinds):", " ".join(f"{sq[dec == j].mean():.2f}" for j in range(10)))

"""Score every theory against the trained transformers. Rules are the ones frozen in PREREG.md."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec

OUTSIDE = ["rate_distortion", "belief_variance", "most_valuable", "learned_first", "equal_shares"]
NAMES = dict(best_code="Best d-number code", whole_dims="Whole dimensions", rate_distortion="Rate–distortion (bits)",
             belief_variance="Largest belief variance", most_valuable="Most valuable belief first",
             learned_first="Learned first", equal_shares="Equal shares")


def load(exp):
    path = os.path.join(spec.RES, f"runs_{exp}.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return [r for r in rows if r["ok"]]


def predictions():
    return json.load(open(os.path.join(spec.RES, "predictions.json")))


def rd_at(pred, frac):
    g = np.array(pred["rd_grid"]); R = np.array(pred["rd_retention"])
    g = np.r_[0, g, 1]; R = np.vstack([np.zeros(R.shape[1]), R, np.ones(R.shape[1])])
    f = float(np.clip(frac, 0, 1))
    return np.array([np.interp(f, g, R[:, k]) for k in range(R.shape[1])])


def half_times(rows):
    """Step at which a wide model first holds half of each belief (log-interpolated), averaged over seeds."""
    out = {}
    for r in rows:
        st = np.array([h["step"] for h in r["hist"]], float); R = np.array([h["retention"] for h in r["hist"]]); t = []
        for k in range(R.shape[1]):
            i = np.argmax(R[:, k] >= 0.5) if (R[:, k] >= 0.5).any() else len(st) - 1
            if i == 0: t.append(st[0] * 0.5 / max(R[0, k], 0.5)); continue
            w = np.clip((0.5 - R[i - 1, k]) / (R[i, k] - R[i - 1, k] + 1e-9), 0, 1)
            t.append(np.exp(np.log(st[i - 1]) * (1 - w) + np.log(st[i]) * w))
        out.setdefault(r["name"], []).append(t)
    return {k: np.mean(v, 0) for k, v in out.items()}


def in_order(curves, dims, order, d):
    ret = [0.0] * len(dims); left = d
    for k in order:
        a = min(left, dims[k]); ret[k] = float(curves[k][a]); left -= a
    return np.array(ret)


def theory_retentions(pred, d, model_frac, half=None):
    w = pred["widths"][str(d)]; K = len(pred["dims"])
    out = {k: np.array(w[k]["retention"]) for k in ("best_code", "whole_dims", "belief_variance", "most_valuable")}
    out["rate_distortion"] = rd_at(pred, model_frac)
    out["equal_shares"] = np.full(K, np.clip(model_frac, 0, 1))
    if half is not None:
        out["learned_first"] = in_order(pred["dim_curves"], pred["dims"], list(np.argsort(half)), d)
    return out


def tournament(exp="plain", wide="plain_wide"):
    P = predictions(); rows = load(exp); H = half_times(load(wide)); recs = []
    for r in rows:
        p = P[r["name"]]; d = r["tags"]["d"]
        if str(d) not in p["widths"]: continue
        obs = np.array(r["final"]["retention"]); fr = r["final"]["frac"]
        th = theory_retentions(p, d, fr, H.get(r["name"]))
        rec = dict(name=r["name"], d=d, seed=r["seed"], obs=obs.tolist(), frac=fr, frac_best=p["widths"][str(d)]["best_code"]["frac"],
                   frac_whole=p["widths"][str(d)]["whole_dims"]["frac"], hard=[f["hard"] for f in r["factors"]], pred={k: v.tolist() for k, v in th.items()})
        rec["err"] = {k: float(np.abs(v - obs).mean()) for k, v in th.items()}
        recs.append(rec)
    return recs


def table(recs):
    names = sorted({k for r in recs for k in r["err"]}, key=lambda k: np.mean([r["err"][k] for r in recs]))
    procs = sorted({r["name"] for r in recs}); rng = np.random.default_rng(0); out = {}
    for k in names:
        by = np.array([np.mean([r["err"][k] for r in recs if r["name"] == p]) for p in procs])
        boot = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(4000)]
        out[k] = dict(error=float(np.mean([r["err"][k] for r in recs])), by_process=float(by.mean()),
                      lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)))
    return out


if __name__ == "__main__":
    for exp in ("plain", "mixed"):
        recs = tournament(exp, exp + "_wide")
        if not recs: continue
        print(f"\n{exp}: {len(recs)} models, {len({r['name'] for r in recs})} processes")
        for k, v in table(recs).items():
            print(f"  {NAMES[k]:30s} error {v['error']:.3f}   per-process mean {v['by_process']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        gap = np.array([r["frac_best"] - r["frac"] for r in recs]); gw = np.array([r["frac_whole"] - r["frac"] for r in recs])
        print(f"  retained share vs best code: mean gap {gap.mean():.3f}, max excess over bound {(-gap).max():.4f}; vs whole dimensions {gw.mean():.3f}")
        W = [r for r in load(exp + "_wide")]
        if W: print("  wide models: retained share mean %.3f, worst %.3f" % (np.mean([r["final"]["frac"] for r in W]), min(r["final"]["frac"] for r in W)))

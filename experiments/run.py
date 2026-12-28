"""Training runs. usage: python run.py EXP [EXP ...]   (results/runs_EXP.jsonl, results/params/EXP/*.npy)

Runs already present in the jsonl are skipped, so an interrupted experiment can be resumed.
"""
import json, os, sys, time, hashlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from beliefbudget.process import Factor, Process
from beliefbudget import ctrain as CT

EVAL_B, EVAL_SEED = 512, 4242
_ev = {}


def evaluator(pd):
    k = json.dumps(pd)
    if k not in _ev:
        if len(_ev) > 6: _ev.clear()
        _ev[k] = CT.Evaluator(spec.pload(pd), spec.T, B=EVAL_B, seed=EVAL_SEED)
    return _ev[k]


def job(exp, name, proc, seed, mod=None, opt=None, snr=1.0, evals=(), phases=None, save=False, **tags):
    """phases: [(until_step, factors)], used for head starts; scoring is always on `proc`."""
    return dict(exp=exp, name=name, factors=spec.pdict(proc), seed=int(seed), mod=mod or {}, opt=opt or {}, snr=float(snr),
                evals=list(evals), phases=[(int(s), spec.pdict(p)) for s, p in phases] if phases else None, save=save, tags=tags)


def key(j):
    return hashlib.md5(json.dumps({k: v for k, v in j.items() if k != "save"}, sort_keys=True).encode()).hexdigest()[:12]


def run(j):
    t0 = time.time(); proc = spec.pload(j["factors"]); ev = evaluator(j["factors"])
    mod = CT.Model(V=proc.V, T=spec.T, **j["mod"]); opt = CT.Opt(**j["opt"])
    out = dict(j, key=key(j))
    try:
        tr = CT.Trainer(mod, opt, proc, j["seed"], j["snr"]); hist = []
        marks = sorted(set([e for e in j["evals"] if e < opt.steps] + [opt.steps] + [s for s, _ in (j["phases"] or [])]))
        for s in marks:
            if j["phases"]:
                cur = next((p for u, p in j["phases"] if tr.step < u), j["factors"])
                tr.eps = np.array([f["eps"] for f in cur], np.float32); tr.u = np.array([f["u"] for f in cur], np.float32)
            tr.run(s - tr.step); hist.append(dict(step=s, **ev.model(tr)))
        out.update(hist=hist, final=hist[-1], loss=float(np.mean(np.concatenate(tr.losses)[-200:])), ok=True)
        if mod.channel:
            out["power_dims"] = mod.d
        if j["save"]:
            d = os.path.join(spec.RES, "params", j["exp"]); os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, out["key"] + ".npy"), tr.p)
    except FloatingPointError:
        out.update(ok=False)
    out["seconds"] = round(time.time() - t0, 1)
    return out


silent = lambda f: Factor(f.n, f.eps, (f.n - 1) / f.n, f.hard)


def experiments():
    X = {}
    st = spec.staircase()
    X["staircase"] = [job("staircase", "staircase", st, 100 + s, dict(d=d), dict(steps=6000), save=True, d=d)
                      for d in [1, 2, 3, 4, 5, 6, 7, 8, 14] for s in range(3)]
    plain, mixed = spec.plain_set(), spec.mixed_set()
    ev_wide = (100, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000, 4000)
    X["plain"] = [job("plain", f"plain{i}", p, 200 + s, dict(d=d), dict(steps=5000), evals=(500, 1000, 2000), save=True, d=d)
                  for i, p in enumerate(plain) for d in range(1, min(p.D - 1, 6) + 1) for s in range(2)]
    X["plain_wide"] = [job("plain_wide", f"plain{i}", p, 300 + s, dict(d=p.D + 6), dict(steps=5000), evals=ev_wide, d=p.D + 6)
                       for i, p in enumerate(plain) for s in range(2)]
    X["mixed"] = [job("mixed", f"mixed{i}", p, 200 + s, dict(d=d), dict(steps=7000), evals=(500, 1000, 2000), d=d)
                  for i, p in enumerate(mixed) for d in range(1, p.D) for s in range(3)]
    X["mixed_wide"] = [job("mixed_wide", f"mixed{i}", p, 300 + s, dict(d=p.D + 6), dict(steps=7000), evals=ev_wide + (5000,), d=p.D + 6)
                       for i, p in enumerate(mixed) for s in range(2)]
    dvb = spec.dims_vs_bits()
    X["dims_vs_bits"] = (
        [job("dims_vs_bits", "dims", dvb, 400 + s, dict(d=d), dict(steps=6000), d=d) for d in (1, 2, 3, 4, 6, 8) for s in range(5)] +
        [job("dims_vs_bits", "bits", dvb, 400 + s, dict(d=16, channel=True), dict(steps=6000), snr=q, snr_=q) for q in (0.5, 1, 2, 4, 8, 16, 32) for s in range(5)] +
        [job("dims_vs_bits", "dims_same_decoder", dvb, 400 + s, dict(d=d, channel=True), dict(steps=6000), snr=400, d=d) for d in (1, 2, 3, 4) for s in range(5)])
    X["share"] = [job("share", f"share{i}", p, 500 + s, m, dict(steps=6000), save=True, arm=a, pair=i)
                  for i, p in enumerate(spec.share_pairs()) for a, m in (("stream1", dict(d=1)), ("stream8_rank1", dict(d=8, rk=1)), ("stream2_rank1", dict(d=2, rk=1)))
                  for s in range(8)]
    pr = spec.share_pairs()
    X["share_layers"] = [job("share_layers", f"share{i}", pr[i], 500 + s, dict(d=1, L=L), dict(steps=6000), pair=i, L=L) for i in (0, 2, 4, 6, 7) for L in (1, 3) for s in range(8)]
    X["grouping"] = [job("grouping", k, spec.grouping(k), 550 + s, dict(d=2), dict(steps=6000), save=True, kind=k) for k in ("mixed", "same") for s in range(16)]
    C = []
    for r in spec.E5_R:
        for hard in (False, True):
            p = spec.contest(r, hard)
            C += [job("contest", "none", p, 600 + s, dict(d=1), dict(steps=7000), evals=(1000,), r=r, hard=hard) for s in range(12)]
    for r in (1.2, 2.0, 3.0):
        for hard in (False, True):
            p = spec.contest(r, hard)
            slow_only = Process((silent(p.factors[0]), p.factors[1])); fast_only = Process((p.factors[0], silent(p.factors[1])))
            for nm, q in (("slow_first", slow_only), ("fast_first", fast_only)):
                C += [job("contest", nm, p, 600 + s, dict(d=1), dict(steps=7000), phases=[(2000, q)], r=r, hard=hard) for s in range(12)]
    for r in (1.0, 2.0, 3.0):
        C += [job("contest", "wide", spec.contest(r, True), 600 + s, dict(d=8), dict(steps=7000), evals=ev_wide + (5000,), r=r, hard=True) for s in range(3)]
    C += [job("contest", "long", spec.contest(3.0, True), 600 + s, dict(d=1), dict(steps=40000), evals=(7000, 20000), r=3.0, hard=True) for s in range(8)]
    X["contest"] = C
    X["slack"] = ([job("slack", "hard", spec.two_easy_one_hard(True), 700 + s, dict(d=d, L=L), dict(steps=7000), d=d, L=L)
                   for d in (1, 2, 3, 4, 6, 8) for L in (2, 3) for s in range(8)] +
                  [job("slack", "plain", spec.two_easy_one_hard(False), 700 + s, dict(d=d, L=2), dict(steps=7000), d=d, L=2) for d in (1, 2, 3, 4) for s in range(8)])
    # Addendum C: experiments asked for by the adversarial review
    X["share_headstart"] = []
    for i in (0, 2, 7):
        q = pr[i]
        for nm, ph in (("A_first", Process((q.factors[0], silent(q.factors[1])))), ("B_first", Process((silent(q.factors[0]), q.factors[1])))):
            X["share_headstart"] += [job("share_headstart", nm, q, 520 + s, dict(d=1), dict(steps=7000), phases=[(2000, ph)], pair=i) for s in range(8)]
    # Addendum D: filter mismatch or first come?
    X["share_dose"] = [job("share_dose", "A_first", pr[0], 540 + s, dict(d=1), dict(steps=7000),
                           phases=[(n, Process((pr[0].factors[0], silent(pr[0].factors[1]))))], pair=0, head_start=n) for n in (25, 50, 100, 200, 400, 800) for s in range(8)]
    X["share_speed"] = [job("share_speed", f"share{i}", pr[i], 560 + s, dict(d=8), dict(steps=5000), evals=(25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000), pair=i) for i in range(9) for s in range(2)]
    X["from_shared"] = [job("from_shared", f"share{i}", pr[i], 580 + s, dict(d=1, L=L), dict(steps=8000), phases=[(3000, pr[0])], pair=i, L=L)
                        for i in (0, 2, 4, 6, 7) for L in (1, 2) for s in range(12)]
    X["contest_wide_headstart"] = []
    for r in (2.0, 3.0):
        q = spec.contest(r, True)
        X["contest_wide_headstart"] += [job("contest_wide_headstart", "fast_first", q, 600 + s, dict(d=8), dict(steps=7000), phases=[(2000, Process((q.factors[0], silent(q.factors[1]))))], r=r) for s in range(6)]
    X["layers_more"] = [job("layers_more", f"share{i}", pr[i], 900 + s, dict(d=1, L=L, noqk=nq), dict(steps=6000), save=True, pair=i, L=L, position_only=nq)
                        for nq in (False, True) for i in (4, 6) for L in (1, 2, 3) for s in range(12)]
    # does the main rule hold in an ordinary architecture? (LayerNorm + learned absolute positions)
    G = dict(ln=True, abspos=True)
    X["gpt2_scarcity"] = [job("gpt2_scarcity", "dims", dvb, 850 + s, dict(d=d, **G), dict(steps=8000), d=d) for d in (3, 4, 5, 6, 8) for s in range(3)]
    X["gpt2_wide"] = ([job("gpt2_wide", f"plain{i}", plain[i], 860 + s, dict(d=plain[i].D + 8, **G), dict(steps=8000), evals=ev_wide + (5000, 6500), d=plain[i].D + 8) for i in (0, 2, 3, 4) for s in range(2)] +
                      [job("gpt2_wide", f"mixed{i}", mixed[i], 860 + s, dict(d=mixed[i].D + 8, **G), dict(steps=8000), evals=ev_wide + (5000, 6500), d=mixed[i].D + 8) for i in range(4) for s in range(2)])
    X["gpt2_mixed"] = [job("gpt2_mixed", f"mixed{i}", mixed[i], 870 + s, dict(d=d, **G), dict(steps=8000), d=d) for i in range(4) for d in range(2, mixed[i].D + 4) for s in range(2)]
    # one belief alone, easy or hard, by depth and width (repeats a pilot with new seeds)
    X["depth"] = [job("depth", "hard" if h else "easy", Process((Factor(*spec.SLOW, h),)), 950 + s, dict(d=d, L=L), dict(steps=6000), d=d, L=L, hard=h)
                  for h in (False, True) for L in (1, 2, 3) for d in (1, 2, 4, 8) for s in range(4)]
    # follow-ups decided after seeing the main runs (exploratory)
    X["staircase_long"] = [job("staircase_long", v, st, 100 + s, dict(d=d, **m), dict(steps=n), variant=v, d=d)
                           for d in (6, 8) for v, m, n in (("24000 steps", {}, 24000), ("8 heads", dict(H=8), 6000)) for s in range(2)]
    X["bits_long"] = [job("bits_long", "bits", dvb, 400 + s, dict(d=16, channel=True), dict(steps=24000), snr=q, snr_=q) for q in (1, 2, 4) for s in range(2)]
    R = []
    variants = dict(heads8=(dict(H=8), {}), layers1=(dict(L=1), {}), layers3=(dict(L=3), {}), mlp256=(dict(m=256), {}),
                    long=({}, dict(steps=20000)), batch256=({}, dict(B=256)), lr_low=({}, dict(lr=2e-3)))
    for i in (0, 2, 3, 4):          # first four plain processes with at most seven dimensions
        p = plain[i]
        for v, (m, o) in (variants.items() if i in (0, 2) else ()):
            R += [job("robust", f"plain{i}", p, 800, dict(d=d, **m), dict(dict(steps=5000), **o), variant=v, d=d)
                  for d in range(1, min(p.D - 1, 5) + 1)]
        R += [job("robust", f"plain{i}", p, 800, dict(d=d, ln=True, abspos=True), dict(steps=8000), variant="gpt2_style", d=d)
              for d in range(2, p.D + 5)]
    X["robust"] = R
    return X


if __name__ == "__main__":
    X = experiments()
    if sys.argv[1:] == ["list"]:
        for k, v in X.items(): print(k, len(v))
        sys.exit()
    for exp in sys.argv[1:]:
        path = os.path.join(spec.RES, f"runs_{exp}.jsonl"); done = set()
        if os.path.exists(path):
            done = {json.loads(l)["key"] for l in open(path)}
        todo = [j for j in X[exp] if key(j) not in done]
        print(exp, len(todo), "runs to do,", len(done), "done", flush=True); t0 = time.time()
        with Pool(2) as pool, open(path, "a") as f:
            for n, r in enumerate(pool.imap_unordered(run, todo, chunksize=1), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                if n % 20 == 0 or n == len(todo): print(exp, n, "/", len(todo), round(time.time() - t0), "s", flush=True)

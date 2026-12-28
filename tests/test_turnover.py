"""Checks of the turnover and start-mark analyses (pythia/turnover.py, pythia/phase6.py) on synthetic data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pythia"))
import phase6 as P6  # noqa: E402
import turnover as TO  # noqa: E402


def test_learning_rate_clock():
    th = TO.THETA
    assert th[0] == 0 and np.all(np.diff(th) >= 0)
    # warm-up is linear from 0 to the peak over 1,430 steps, then cosine decay to 10% of the peak
    assert abs((th[1430] - th[0]) - 1430 / 2) < 1
    assert abs((th[TO.T] - th[TO.T - 1]) - 0.1) < 1e-3
    # total budget: warm-up half-area plus the cosine part, 0.55 of the decay steps
    assert abs(th[TO.T] - (1430 / 2 + 0.55 * (TO.T - 1430))) < 2
    assert abs(TO.curve(TO.T) - TO.A_L) < 1e-9
    assert TO.curve(4000) < TO.curve(64000) < TO.curve(142000)


def _runs(n_tok, start_share, seed=0):
    """Two starts; six runs; a lasting mark of the start worth `start_share` of the disagreement."""
    rng = np.random.default_rng(seed)
    path = rng.gamma(2, 1.5, n_tok)
    starts = {s: rng.normal(0, np.sqrt(start_share), n_tok) for s in ["orig", "s1", "s2"]}
    runs = {}
    for r in P6.SAME + P6.DIFF:
        s = "orig" if r in P6.SAME else ("s1" if r.endswith("seed1") else "s2")
        runs[r] = path + starts[s] + rng.normal(0, np.sqrt(1 - start_share), n_tok)
    return runs


def _lasting(runs):
    def get(name, step):
        return runs[name]
    m = np.ones(len(next(iter(runs.values()))), bool)
    old = P6.STEPS
    P6.STEPS = []  # no course
    try:
        return P6.stats(get, m, np.ones(m.sum()), synthetic=True)["lasting_share"]
    finally:
        P6.STEPS = old


def test_lasting_share_is_recovered():
    # other-start pairs carry 2 x start variance more than same-start pairs, so the share is start/(start+noise)
    assert abs(_lasting(_runs(200_000, 0.0))) < 0.02
    assert abs(_lasting(_runs(200_000, 0.2)) - 0.2) < 0.02


def test_persistence_ignores_a_shift_of_the_mean():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    w = np.ones(5000)
    assert abs(P6.corr_w(a, b, w) - P6.corr_w(a + 3.0, b - 1.0, w)) < 1e-12
    assert abs(P6.wvar(a + 5.0, w) - P6.wvar(a, w)) < 1e-9

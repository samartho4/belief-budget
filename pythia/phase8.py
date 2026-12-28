"""Is the checkpoint-specific part a property of the PolyPythias runs? (PREREG.md, Addendum S)

    python pythia/phase8.py

Outputs: results/pythia/outcomes_s.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3 as P3  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import RES  # noqa: E402


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    D, _ = P3.setup()
    m = D["m"]
    runs = {"original": "pythia-14m", "seed1": "pythia-14m-seed1", "seed2": "pythia-14m-seed2"}
    y = {(k, s): load_loss(r, s)[m] for k, r in runs.items() for s in (142000, 143000)}
    out = {"checkpoint_specific": {}}
    for a, b in [("original", "seed1"), ("original", "seed2"), ("seed1", "seed2")]:
        d142 = y[(a, 142000)] - y[(b, 142000)]
        d143 = y[(a, 143000)] - y[(b, 143000)]
        out["checkpoint_specific"][f"{a}|{b}"] = 1 - corr(d142, d143)
    # each run's own change between the two checkpoints (variance, means removed)
    out["own_change_var"] = {k: float(np.var(y[(k, 143000)] - y[(k, 142000)])) for k in runs}
    out["mean_loss_seed2"] = {s: float(load_loss("pythia-14m-seed2", s).mean()) for s in (32000, 64000, 141000, 142000, 143000)}
    cs = out["checkpoint_specific"]
    out["checks"] = {"S1": cs["seed1|seed2"] >= 1.3 * cs["original|seed1"],
                     "S2": out["mean_loss_seed2"][143000] > out["mean_loss_seed2"][32000]}
    (RES / "outcomes_s.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
